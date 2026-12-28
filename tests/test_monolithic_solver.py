"""Numerical correctness, tableau, rates_jvp, guard, restart, parity, and #160 LA tests."""

import math
import pickle
import sys

import numpy as np
import pytest
from scipy.linalg import expm

from porousmedialab import (
    Column,
    Fixed,
    MonolithicSolverError,
    NegativeConcentrationError,
    NoFlux,
    TotalFlux,
    _monolithic,
    reaction_backend,
    reaction_ir,
    reaction_lowering,
    stretched_grid,
)

_HAS_NUMBA = reaction_backend.available()
_BACKENDS = ['numpy', 'compiled'] if _HAS_NUMBA else ['numpy']


def test_rodas3_tableau_conditions_d5():
    """Verify Rodas3 exact rational order-3, stiff accuracy, L-stability, DAE, and ledger weights."""
    gamma = _monolithic.GAMMA
    A = np.array(_monolithic.A, dtype=np.float64)
    C = np.array(_monolithic.C, dtype=np.float64)
    m = np.array(_monolithic.M_VEC, dtype=np.float64)
    e = np.array(_monolithic.E_VEC, dtype=np.float64)
    b_stored = np.array(_monolithic.B_VEC, dtype=np.float64)

    # Convert KPP (A, C, m) to standard Hairer-Wanner (alpha, gamma_mat, b_hw)
    Gamma_inv = np.eye(4) / gamma - C
    Gamma = np.linalg.inv(Gamma_inv)
    alpha = A @ Gamma
    gamma_mat = Gamma - np.diag(np.diag(Gamma))
    beta = alpha + gamma_mat
    beta_full = alpha + Gamma  # diagonal = gamma
    b_hw = m @ Gamma
    b_hat = (m - e) @ Gamma

    # Ledger weights b = m @ Gamma == (5/6, -1/6, -1/6, 1/2)
    np.testing.assert_allclose(b_hw, b_stored, rtol=0, atol=1e-15)
    assert abs(np.sum(b_hw) - 1.0) <= 1e-15
    assert abs(np.sum(b_hat) - 1.0) <= 1e-15

    # Stiff accuracy: last row of alpha + Gamma equals b_hw
    np.testing.assert_allclose(beta_full[-1], b_hw, rtol=0, atol=1e-15)

    # Order 1, 2, 3 conditions (Hairer & Wanner IV.7 Table 7.1)
    c_vec = alpha.sum(axis=1)
    b_beta = b_hw @ beta_full
    assert abs(b_hw.sum() - 1.0) <= 1e-15
    assert abs(b_beta.sum() - 0.5) <= 1e-15
    assert abs(b_hw @ (c_vec ** 2) - 1.0 / 3.0) <= 1e-15
    assert abs((b_hw @ beta_full) @ beta_full.sum(axis=1) - 1.0 / 6.0) <= 1e-15

    # Embedded order 2
    assert abs(b_hat.sum() - 1.0) <= 1e-15
    assert abs((b_hat @ beta_full).sum() - 0.5) <= 1e-15

    # Index-1 DAE order-3 condition (HW VI.4): b^T beta_full^{-1} c^2 == 1
    beta_inv = np.linalg.inv(beta_full)
    assert abs(b_hw @ beta_inv @ (c_vec ** 2) - 1.0) <= 1e-15
    assert abs(b_hat @ beta_inv @ (c_vec ** 2) - 1.0) <= 1e-15

    # Stability function R(z) and R_hat(z) at z -> -inf and z = -1e8
    def _R(z, weights):
        I4 = np.eye(4)
        M = I4 - z * beta_full
        return 1.0 + z * float(weights @ np.linalg.solve(M, np.ones(4)))

    # R(inf) = 1 - b^T beta_full^{-1} 1
    r_inf = 1.0 - float(b_hw @ np.linalg.solve(beta_full, np.ones(4)))
    r_hat_inf = 1.0 - float(b_hat @ np.linalg.solve(beta_full, np.ones(4)))
    assert abs(r_inf) <= 1e-15
    assert abs(r_hat_inf) <= 1e-15
    assert abs(_R(-1e8, b_hw)) <= 1e-6

    if _HAS_NUMBA:
        from porousmedialab import _monolithic_numba as mn
        assert mn._GAMMA == gamma
        assert (mn._C21, mn._C31, mn._C32, mn._C41, mn._C42, mn._C43) == (
            C[1, 0], C[2, 0], C[2, 1], C[3, 0], C[3, 1], C[3, 2])
        assert (mn._A31, mn._A41, mn._A43) == (A[2, 0], A[3, 0], A[3, 2])
        assert (mn._M1, mn._M3, mn._M4) == (m[0], m[2], m[3])
        assert (mn._B1, mn._B2, mn._B3, mn._B4) == tuple(b_stored)
        assert mn._B12 == _monolithic._B12
        assert mn._CBAR_K0 == _monolithic._CBAR_K0
        assert mn._CBAR_K2 == _monolithic._CBAR_K2


@pytest.mark.parametrize('backend', _BACKENDS)
def test_stiff_rotated_2x2_update_m4(backend):
    """Rotated 2x2 stiff system (lambda = -1e12, -1) verifies textbook commit update (M4)."""
    theta = 0.7
    c, s = math.cos(theta), math.sin(theta)
    Q = np.array([[c, -s], [s, c]])
    lam = np.array([-1e12, -1.0])
    A_mat = Q @ np.diag(lam) @ Q.T

    col = Column.from_grid(np.array([0.0, 1.0]), 1.0, 0.1, streaming=True,
                           ode_method='batched_stiff', coupling='monolithic',
                           reaction_backend=backend, negative_policy='allow',
                           non_negative_rates=False, rtol=1e-6, atol=1e-10)
    y0 = Q @ np.array([1.0, 1.0])
    col.add_species('u', theta=1.0, init_conc=y0[0], mobile=False, negative_policy='allow')
    col.add_species('v', theta=1.0, init_conc=y0[1], mobile=False, negative_policy='allow')
    col.constants.update(a00=A_mat[0, 0], a01=A_mat[0, 1], a10=A_mat[1, 0], a11=A_mat[1, 1])
    col.dcdt['u'] = 'a00 * u + a01 * v'
    col.dcdt['v'] = 'a10 * u + a11 * v'

    dt = 0.1
    col.step(dt)
    y_exact = Q @ np.array([0.0, math.exp(lam[1] * dt)])
    y_got = np.array([col.state['u'][0], col.state['v'][0]])
    modal_got = Q.T @ y_got
    assert abs(modal_got[0]) <= 1e-12
    assert np.max(np.abs(y_got - y_exact)) <= 1e-5


def _assert_rates_jvp_fd(prog, Y, V, consts, nodes, ph_row, dR):
    eps = 1e-7
    mask = np.arange(Y.shape[0]) != ph_row
    Y_p = Y.copy()
    Y_m = Y.copy()
    Y_p[mask] += eps * V[mask]
    Y_m[mask] -= eps * V[mask]
    R_p, _ = prog.rates_jvp(Y_p, V, consts, nodes)
    R_m, _ = prog.rates_jvp(Y_m, V, consts, nodes)
    np.testing.assert_allclose(dR, (R_p - R_m) / (2.0 * eps), rtol=1e-5, atol=1e-7)


def test_rates_jvp_identity_random_and_kinks_d6_m9():
    """Verify sum_r nu_rs (w_r / kappa_s) dR_r == (J_chem V)_s at random and kink states."""
    x = np.linspace(0.0, 1.0, 12)
    col = Column.from_grid(x, 0.1, 0.01, streaming=True, ode_method='batched_stiff',
                           coupling='monolithic', ph_coupling='implicit',
                           porosity=lambda z: 0.85 - 0.1 * z, negative_policy='raise')
    col.add_species('O2', D=10.0, init_conc=0.2, phase='aqueous', top=Fixed(0.2), bottom=NoFlux())
    col.add_species('Fe2', D=5.0, init_conc=0.1, phase='aqueous', top=NoFlux(), bottom=NoFlux())
    col.add_species('OM', D=1.0, init_conc=5.0, phase='solid', density=2.5, top=NoFlux(), bottom=NoFlux())
    col.add_species('DIC', D=8.0, init_conc=2.0, phase='aqueous', top=Fixed(2.0), bottom=NoFlux())
    col.add_species('Bg', D=8.0, init_conc=0.0, phase='aqueous', top=NoFlux(), bottom=NoFlux())
    col.add_acid(['H2CO3', 'HCO3', 'CO3'], pKa=[6.3, 10.3], charge=0, total='DIC')
    col.add_background_charge('Bg')
    col.constants.update(k_ox=50.0, km=0.05, k_fe=200.0, c_eq=0.15, k_prec=10.0)
    # Mix of phase-converted reactions, Monod, implicit pH diagnostic, where() switch, and sign-changing kink
    col.add_reaction('ox_min', 'OM + O2 -> DIC', 'k_ox * OM * O2 / (km + O2)', per='solid')
    col.add_reaction('fe_ox', '4 Fe2 + O2 -> ', 'where(O2 > 0.05, k_fe * Fe2 * O2 * CO3, 0.0)', per='aqueous')
    # Sign-changing argument clamped by non_negative_rates=True (kink at O2 == Fe2 == 0, kills M9)
    col.add_reaction('fe_prec', 'Fe2 -> ', 'k_prec * (O2 - Fe2)', per='aqueous')

    snap = col._reaction_setup_snapshot()
    snap._expression_check()
    _, prog, _ = snap._batched_program(snap._negative_policies())
    consts = snap._reaction_constants()
    names = tuple(snap.species)
    S = len(names)
    N = snap.N
    ph_row = names.index('pH')
    rate_names, rate_theta = _monolithic.build_rate_weights(snap)
    caps = np.array([snap._capacity(snap.species[nm]) for nm in names])
    # Stoichiometry matrix nu[s, r]
    nu = np.zeros((S, len(rate_names)))
    r_idx = {r: i for i, r in enumerate(rate_names)}
    for rxn in snap.reaction_table().reactions:
        ri = r_idx[rxn.name]
        for sp_n, coef in rxn.stoichiometry.items():
            nu[names.index(sp_n), ri] += float(coef)

    rng = np.random.default_rng(42)
    nodes = np.arange(N)

    # Test 100 random states plus exact kink states (O2==0.05, O2==0 & Fe2==0)
    for trial in range(105):
        Y = rng.uniform(0.01, 2.0, size=(S, N))
        Y[ph_row] = 7.0
        V = rng.normal(size=(S, N))
        V[ph_row] = 0.0
        if trial == 100:
            # Exact kink at O2==0, Fe2==0: dR/dO2 = +k_prec (active), dR/dFe2 = max(-k_prec, 0) = 0 (#155)
            Y[names.index('O2'), :] = 0.0
            Y[names.index('Fe2'), :] = 0.0
            V[:, :] = 0.0
            V[names.index('O2'), :] = 1.0
            V[names.index('Fe2'), :] = 1.0
        elif trial > 100:
            Y[names.index('O2'), :4] = 0.05
            Y[names.index('O2'), 4:8] = 0.0
            Y[names.index('Fe2'), 4:8] = 0.0

        _, J = prog.rhs_jac(Y, consts, nodes)
        JV = np.einsum('nij,jn->in', J, V)
        R, dR = prog.rates_jvp(Y, V, consts, nodes)
        # Reconstruct (J V)_s = sum_r nu[s, r] * (w_r / cap_s) * dR_r
        recon = np.einsum('sr,rn,rn->sn', nu, rate_theta, dR) / caps
        mask = np.arange(S) != ph_row
        term_scale = np.einsum('nij,jn->in', np.abs(J), np.abs(V))
        denom = np.maximum.reduce([np.abs(JV[mask]), np.abs(recon[mask]), term_scale[mask], np.full_like(JV[mask], 1e-12)])
        rel = float(np.max(np.abs(JV[mask] - recon[mask]) / denom))
        assert rel <= 1e-14, f"trial {trial}: rates_jvp rel mismatch {rel:.3e}"

        # Explicitly check #155 one-sided kink gating at O2==0, Fe2==0 (kills M9)
        if trial == 100:
            prec_row = r_idx['fe_prec']
            # dR = (+k_prec)*1 + 0*1 = +10.0 (without kink gating: 0.0 or 0)
            np.testing.assert_allclose(dR[prec_row], 10.0, rtol=0, atol=1e-14)
        elif trial < 5:
            _assert_rates_jvp_fd(prog, Y, V, consts, nodes, ph_row, dR)


@pytest.mark.parametrize('backend', _BACKENDS)
def test_p1_analytic_diffusion_reaction(backend):
    """P-1(a): 1-species linear diffusion-decay vs discrete steady (L<=0.3) and expm transient (L=1.0)."""
    phi = 0.9
    D = 334.0
    C0 = 0.3
    dt_day = 1.0 / 365.0
    t_total = 10.0 * dt_day
    x = stretched_grid(10.0, 0.02, 0.5, growth=1.08)

    for L_cm in (0.05, 0.1, 0.3, 1.0):
        k = D / (L_cm ** 2)
        col = Column.from_grid(x, t_total, dt_day, streaming=True, ode_method='batched_stiff',
                               coupling='monolithic', reaction_backend=backend,
                               porosity=phi, rtol=1e-6, atol=1e-12)
        col.add_species('O2', D=D, init_conc=0.0, phase='aqueous', top=Fixed(C0), bottom=NoFlux())
        col.constants['k'] = k
        col.add_reaction('sink', 'O2 -> ', 'k * O2', per='aqueous')

        rep = None
        for _ in range(10):
            rep = col.step(dt_day)
        day10_flux_rate = -rep.top_flux['O2'] / dt_day

        # Build the exact same semi-discrete FV operator on the same grid
        tr = _monolithic.build_transport(col, dt_day)
        N = col.N
        A_op = np.zeros((N, N))
        for n in range(N):
            if not tr.pinned[0, n]:
                A_op[n, n] = tr.diag_t[0, n] - k
                if n > 0:
                    A_op[n, n - 1] = tr.sub_t[0, n - 1]
                if n < N - 1:
                    A_op[n, n + 1] = tr.sup_t[0, n]
        # Exact semi-discrete steady state: A_int C_int = -A_{int, 0} C0
        C_steady = np.zeros(N)
        C_steady[0] = C0
        rhs_int = -A_op[1:, 0] * C0
        C_steady[1:] = np.linalg.solve(A_op[1:, 1:], rhs_int)
        J_steady = tr.L_face[0, 0] * C_steady[0] + tr.R_face[0, 0] * C_steady[1] + tr.masses[0, 0] * k * C_steady[0]

        if L_cm <= 0.3:
            rel_err = abs(day10_flux_rate - J_steady) / abs(J_steady)
            assert rel_err <= 1e-6, f"L={L_cm} ({backend}): rel_err={rel_err:.3e}"
        else:
            # Exact semi-discrete transient mean flux over day 10: [9*dt, 10*dt]
            # Augmented system for integral over [t_a, t_b] using expm
            # C(t) = C_steady + expm(A_int * t) @ (C_0_int - C_steady_int)
            A_int = A_op[1:, 1:]
            diff0 = -C_steady[1:]
            t_a, t_b = 9.0 * dt_day, 10.0 * dt_day
            # Integral_{t_a}^{t_b} (C_1(t) - C_steady_1) dt
            int_diff = np.linalg.solve(A_int, (expm(A_int * t_b) - expm(A_int * t_a)) @ diff0)
            C1_mean = C_steady[1] + int_diff[0] / dt_day
            J_exact_day10 = (
                tr.L_face[0, 0] * C0 + tr.R_face[0, 0] * C1_mean + tr.masses[0, 0] * k * C0
            )
            rel_err = abs(day10_flux_rate - J_exact_day10) / abs(J_exact_day10)
            assert rel_err <= 1e-6, f"L=1.0 ({backend}): rel_err={rel_err:.3e}"


@pytest.mark.parametrize('backend', _BACKENDS)
def test_p3_max_step_and_rtol_invariance_m10(backend):
    """P-3 & M10: max_step controls sub-step count and preserves fluxes."""
    x = stretched_grid(5.0, 0.05, 0.5, growth=1.15)
    dt = 0.01

    def _run(max_step, rtol):
        col = Column.from_grid(x, 0.1, dt, streaming=True, ode_method='batched_stiff',
                               coupling='monolithic', reaction_backend=backend,
                               porosity=0.85, rtol=rtol, atol=1e-10, max_step=max_step)
        col.add_species('O2', D=200.0, init_conc=0.05, phase='aqueous', top=Fixed(0.25), bottom=NoFlux())
        col.add_species('OM', D=5.0, init_conc=2.0, phase='solid', top=TotalFlux(5.0), bottom=NoFlux())
        col.constants.update(k=30.0, km=0.02)
        col.add_reaction('resp', 'OM + O2 -> ', 'k * OM * O2 / (km + O2)', per='solid')
        return col.step(dt)

    r_coarse = _run(None, 1e-4)
    n_cap = max(40, r_coarse.monolithic_solver_stats.accepted_steps + 25)
    cap = dt / n_cap
    r_cap = _run(cap, 1e-4)
    r_tight = _run(None, 1e-6)

    # M10 check: max_step strictly caps sub-steps beyond the uncapped count
    assert r_cap.monolithic_solver_stats.accepted_steps >= n_cap
    assert r_cap.monolithic_solver_stats.accepted_steps > r_coarse.monolithic_solver_stats.accepted_steps
    assert r_cap.monolithic_solver_stats.max_step_taken <= cap * (1.0 + 1e-12)

    # Flux invariance
    f_ref = -r_tight.top_flux['O2']
    assert abs((-r_cap.top_flux['O2']) - f_ref) / f_ref <= 5e-3
    assert abs((-r_coarse.top_flux['O2']) - f_ref) / f_ref <= 2e-2


@pytest.mark.parametrize('backend', _BACKENDS)
def test_positivity_guard_crossing_recovery_and_clip_d7_m7(backend):
    """D-7 & M7: synthetic crossing -> positivity rejection, opening < -ntol recovery, 'clip' booking."""
    x = np.linspace(0.0, 1.0, 7)
    dt = 0.1

    # 1. Synthetic crossing: loose error tol so trial overshoots 0, positivity guard halves h and succeeds
    col_g = Column.from_grid(x, 1.0, dt, streaming=True, ode_method='batched_stiff',
                             coupling='monolithic', reaction_backend=backend,
                             negative_policy='raise', negative_tol=1e-6, rtol=10.0, atol=1e-6,
                             non_negative_rates=True, porosity=0.8)
    col_g.add_species('A', theta=1.0, init_conc=1e-3, mobile=False)
    col_g.constants.update(k=1.0, km=1e-6)
    col_g.dcdt['A'] = '-k * A / (km + A)'
    rep_g = col_g.step(dt)
    assert rep_g.monolithic_solver_stats.positivity_rejected >= 1
    assert float(np.min(col_g.state['A'])) >= -10.0 * 1e-6

    # 2. Opening state already below -ntol (kills M7): accepted, recovers, counts negative_policy_events
    init_neg = np.full(x.size, -30e-8)
    col_rec = Column.from_grid(x, 1.0, dt, streaming=True, ode_method='batched_stiff',
                               coupling='monolithic', reaction_backend=backend,
                               negative_policy='raise', negative_tol=None, rtol=1e-4, atol=1e-8,
                               porosity=0.8)
    col_rec.add_species('A', D=1e-3, init_conc=init_neg, phase='aqueous', top=Fixed(0.0), bottom=NoFlux())
    col_rec.constants['k'] = 0.0
    col_rec.dcdt['A'] = 'k * A'
    rep_rec = col_rec.step(1e-4)
    assert rep_rec.monolithic_solver_stats.accepted_steps >= 1
    assert rep_rec.monolithic_solver_stats.negative_policy_events >= 1
    assert float(np.min(col_rec.state['A'])) >= -30e-8 - 1e-15

    # 3. 'clip' species crossing below 0: clipped at commit and mass_balance() closes <= 1e-12
    col_c = Column.from_grid(x, 1.0, dt, streaming=True, ode_method='batched_stiff',
                             coupling='monolithic', reaction_backend=backend,
                             negative_policy='clip', non_negative_rates=False, rtol=1e-4, atol=1e-8,
                             porosity=0.8)
    col_c.add_species('A', theta=1.0, init_conc=0.01, mobile=False)
    col_c.constants['sink'] = 1.0
    col_c.dcdt['A'] = '-sink'
    rep_c = col_c.step(dt)
    assert np.all(col_c.state['A'] == 0.0)
    assert rep_c.monolithic_solver_stats.clamp_count == x.size
    assert rep_c.clamp_count == x.size
    assert rep_c.clamp_amounts['A'] > 0.0
    assert col_c.mass_balance().species['A'].relative_residual <= 1e-12


@pytest.mark.parametrize('backend', _BACKENDS)
def test_restart_determinism_d3_m8(backend):
    """D-3 & M8: splitting a 5-step run via get_state/set_state and pickle matches unsplit <= 1e-14."""
    x = stretched_grid(2.0, 0.05, 0.3, growth=1.15)
    dt = 0.02

    def _make():
        col = Column.from_grid(x, 1.0, dt, streaming=True, ode_method='batched_stiff',
                               coupling='monolithic', ph_coupling='implicit',
                               reaction_backend=backend, porosity=0.85, rtol=1e-5, atol=1e-9)
        col.add_species('O2', D=100.0, init_conc=0.05, phase='aqueous', top=Fixed(0.25), bottom=NoFlux())
        col.add_species('DIC', D=60.0, init_conc=1.5, phase='aqueous', top=Fixed(1.5), bottom=NoFlux())
        col.add_species('Bg', D=60.0, init_conc=0.0, phase='aqueous', top=NoFlux(), bottom=NoFlux())
        col.add_species('OM', D=2.0, init_conc=3.0, phase='solid', top=TotalFlux(2.0), bottom=NoFlux())
        col.add_acid(['H2CO3', 'HCO3', 'CO3'], pKa=[6.3, 10.3], charge=0, total='DIC')
        col.add_background_charge('Bg')
        col.constants.update(k=15.0, km=0.03)
        col.add_reaction('resp', 'OM + O2 -> DIC', 'k * OM * O2 / (km + O2)', per='solid')
        return col

    # Unsplit 5-day run
    ref = _make()
    ref_reports = [ref.step(dt) for _ in range(5)]

    # Split at every day via get_state/set_state
    split_state = _make()
    st_reports = []
    for k in range(5):
        if k > 0:
            saved = split_state.get_state()
            split_state = _make()
            split_state.set_state(saved)
        st_reports.append(split_state.step(dt))

    # Split at every day via pickle
    split_pkl = _make()
    pkl_reports = []
    for k in range(5):
        if k > 0:
            split_pkl = pickle.loads(pickle.dumps(split_pkl))
        pkl_reports.append(split_pkl.step(dt))

    for k in range(5):
        for other_reports in (st_reports, pkl_reports):
            # Step counts must be identical (kills M8 if h carried across step())
            assert other_reports[k].monolithic_solver_stats.attempts == ref_reports[k].monolithic_solver_stats.attempts
            assert other_reports[k].monolithic_solver_stats.accepted_steps == ref_reports[k].monolithic_solver_stats.accepted_steps
            for sp in ('O2', 'DIC', 'Bg', 'OM'):
                np.testing.assert_allclose(other_reports[k].top_flux[sp], ref_reports[k].top_flux[sp], rtol=1e-14, atol=1e-15)
    for sp in ('O2', 'DIC', 'Bg', 'OM'):
        np.testing.assert_allclose(split_state.state[sp], ref.state[sp], rtol=1e-14, atol=1e-15)
        np.testing.assert_allclose(split_pkl.state[sp], ref.state[sp], rtol=1e-14, atol=1e-15)


@pytest.mark.skipif(not _HAS_NUMBA, reason='Numba not installed')
def test_numpy_vs_compiled_parity_d2():
    """D-2: NumPy banded vs compiled SCC block-Thomas agree <= 1e-6 rel and +-5% step counts."""
    x = stretched_grid(3.0, 0.05, 0.3, growth=1.12)
    dt = 0.02

    def _run(backend):
        col = Column.from_grid(x, 1.0, dt, streaming=True, ode_method='batched_stiff',
                               coupling='monolithic', ph_coupling='implicit',
                               reaction_backend=backend, porosity=0.85, rtol=1e-5, atol=1e-9)
        col.add_species('O2', D=150.0, init_conc=0.05, phase='aqueous', top=Fixed(0.25), bottom=NoFlux())
        col.add_species('DIC', D=80.0, init_conc=2.0, phase='aqueous', top=Fixed(2.0), bottom=NoFlux())
        col.add_species('Bg', D=80.0, init_conc=0.0, phase='aqueous', top=NoFlux(), bottom=NoFlux())
        col.add_species('OM', D=3.0, init_conc=4.0, phase='solid', top=TotalFlux(3.0), bottom=NoFlux())
        col.add_nonlocal_exchange('O2', 5.0 * np.exp(-x))
        col.add_acid(['H2CO3', 'HCO3', 'CO3'], pKa=[6.3, 10.3], charge=0, total='DIC')
        col.add_background_charge('Bg')
        col.constants.update(k=25.0, km=0.02)
        col.add_reaction('resp', 'OM + O2 -> DIC', 'k * OM * O2 / (km + O2)', per='solid')
        reps = [col.step(dt) for _ in range(3)]
        return col, reps

    col_np, reps_np = _run('numpy')
    col_cp, reps_cp = _run('compiled')
    for sp in ('O2', 'DIC', 'Bg', 'OM'):
        np.testing.assert_allclose(col_cp.state[sp], col_np.state[sp], rtol=1e-6, atol=1e-12)
        np.testing.assert_allclose(reps_cp[-1].top_flux[sp], reps_np[-1].top_flux[sp], rtol=1e-6, atol=1e-12)
        np.testing.assert_allclose(reps_cp[-1].bottom_flux[sp], reps_np[-1].bottom_flux[sp], rtol=1e-6, atol=1e-12)
        np.testing.assert_allclose(reps_cp[-1].nonlocal_[sp], reps_np[-1].nonlocal_[sp], rtol=1e-6, atol=1e-12)
        np.testing.assert_allclose(reps_cp[-1].reaction_amounts[sp], reps_np[-1].reaction_amounts[sp], rtol=1e-6, atol=1e-12)
    np.testing.assert_allclose(reps_cp[-1].rate_amounts['resp'], reps_np[-1].rate_amounts['resp'], rtol=1e-6, atol=1e-12)
    np.testing.assert_allclose(col_cp.profiles['pH'], col_np.profiles['pH'], rtol=0, atol=1e-6)
    acc_np = col_np.monolithic_solver_stats.accepted_steps
    acc_cp = col_cp.monolithic_solver_stats.accepted_steps
    assert abs(acc_cp - acc_np) <= max(1, int(0.05 * acc_np))
    rej_np = col_np.monolithic_solver_stats.rejected_steps
    rej_cp = col_cp.monolithic_solver_stats.rejected_steps
    assert abs(rej_cp - rej_np) <= max(1, int(0.05 * max(rej_np, 1)))


def _dense_block_tridiag(S, N, active_idx, J_chem, diag_t, sub_t, sup_t, pinned, h):
    inv_hg = 1.0 / (h * _monolithic.GAMMA)
    S_act = len(active_idx)
    n_unk = N * S_act
    M = np.zeros((n_unk, n_unk), dtype=np.float64)
    for n in range(N):
        r0 = n * S_act
        for ii, s in enumerate(active_idx):
            if pinned[s, n]:
                M[r0 + ii, r0 + ii] = inv_hg
            else:
                for jj, sj in enumerate(active_idx):
                    M[r0 + ii, r0 + jj] = -J_chem[n, s, sj]
                M[r0 + ii, r0 + ii] += inv_hg - diag_t[s, n]
                if n > 0:
                    M[r0 + ii, (n - 1) * S_act + ii] = -sub_t[s, n - 1]
                if n < N - 1:
                    M[r0 + ii, (n + 1) * S_act + ii] = -sup_t[s, n]
    return M


@pytest.mark.parametrize('backend', _BACKENDS)
def test_ph_row_excluded_from_norm_and_active_m3(backend):
    """M3: pH row is excluded from active unknowns, norm (both backends), and public step()."""
    x = np.linspace(0.0, 1.0, 5)
    col = Column.from_grid(x, 0.1, 0.01, streaming=True, ode_method='batched_stiff',
                           coupling='monolithic', ph_coupling='implicit',
                           reaction_backend=backend, porosity=0.8)
    col.add_species('DIC', D=1.0, init_conc=1.0, phase='aqueous', top=Fixed(1.0), bottom=NoFlux())
    col.add_species('Bg', D=1.0, init_conc=0.1, phase='aqueous', top=Fixed(0.1), bottom=NoFlux())
    col.add_acid(['H2CO3', 'HCO3', 'CO3'], pKa=[6.3, 10.3], charge=0, total='DIC')
    col.add_background_charge('Bg')
    snap = col._reaction_setup_snapshot()
    tr = _monolithic.build_transport(snap, 0.01)
    assert tr.ph_row >= 0
    assert np.all(tr.pinned[tr.ph_row])
    assert tr.ph_row not in tr.active_idx
    Y = np.ones((tr.S_tot, tr.N), dtype=np.float64)
    K0 = np.zeros_like(Y)
    K3 = np.zeros_like(Y)
    K3[tr.ph_row, :] = 1e12  # huge perturbation on pH row must NOT enter norm
    atol = np.full(tr.S_tot, 1e-8)
    if backend == 'numpy':
        _, err = _monolithic._numpy_trial_error(tr, ~tr.pinned, Y, (K0, K0, K0, K3), 0, 1e-4, atol)
        assert err == 0.0
    else:
        from porousmedialab import _monolithic_numba as mn
        Ynew = np.empty((tr.N, tr.S_tot), dtype=np.float64)
        err = mn.weighted_max_norm_and_update(
            np.ascontiguousarray(Y.T), np.ascontiguousarray(K0.T),
            np.ascontiguousarray(K0.T), np.ascontiguousarray(K3.T),
            tr.pinned, 1e-4, atol, mn._M1, mn._M3, mn._M4, Ynew)
        assert err == 0.0
    # Public Column.step() advances cleanly with finite pH and exact closure
    rep = col.step(0.01)
    assert rep.monolithic_solver_stats.accepted_steps >= 1
    assert np.all(np.isfinite(col.profiles['pH']))


def test_error_norm_is_weighted_max_not_rms_m2():
    """Weighted max norm > 1.0 even when RMS norm over many nodes is < 1.0."""
    S_tot, N = 2, 100
    pinned = np.zeros((S_tot, N), dtype=np.bool_)
    Y = np.ones((S_tot, N), dtype=np.float64)
    K0 = np.zeros_like(Y)
    K3 = np.zeros_like(Y)
    K3[0, 50] = 5.0 * (1e-8 + 1e-4)  # single spike = 5.0 -> max=5.0 > 1, RMS=5/sqrt(200)=0.35 < 1
    atol = np.full(S_tot, 1e-8)

    class _Tr:
        pass
    tr = _Tr()
    tr.pinned = pinned
    _, err_np = _monolithic._numpy_trial_error(tr, ~pinned, Y, (K0, K0, K0, K3), 0, 1e-4, atol)
    assert err_np > 4.9
    if _HAS_NUMBA:
        from porousmedialab import _monolithic_numba as mn
        Ynew = np.empty((N, S_tot), dtype=np.float64)
        err_nb = mn.weighted_max_norm_and_update(
            np.ascontiguousarray(Y.T), np.ascontiguousarray(K0.T),
            np.ascontiguousarray(K0.T), np.ascontiguousarray(K3.T),
            pinned, 1e-4, atol, mn._M1, mn._M3, mn._M4, Ynew)
        assert err_nb > 4.9


@pytest.mark.parametrize('backend', _BACKENDS)
def test_column_weighted_max_norm_invariant_to_inert_nodes(backend):
    """Column-level weighted max norm: adding inert nodes does not dilute step control or accuracy."""
    dt = 0.05

    def _run(n_nodes):
        col = Column.from_grid(np.linspace(0.0, 1.0, n_nodes), 0.1, dt, streaming=True,
                               ode_method='batched_stiff', coupling='monolithic',
                               reaction_backend=backend, rtol=1e-3, atol=1e-8, porosity=1.0)
        col.add_species('A', theta=1.0, init_conc=1.0, mobile=False)
        k_prof = np.zeros(n_nodes, dtype=np.float64)
        k_prof[0] = 200.0
        col.constants['k'] = k_prof
        col.add_reaction('decay', 'A -> ', 'k * A')
        rep = col.step(dt)
        return col, rep

    col_small, rep_small = _run(2)
    col_large, rep_large = _run(200)
    assert rep_large.monolithic_solver_stats.accepted_steps == rep_small.monolithic_solver_stats.accepted_steps
    assert rep_large.monolithic_solver_stats.rejected_steps == rep_small.monolithic_solver_stats.rejected_steps
    assert col_large.state['A'][0] == pytest.approx(col_small.state['A'][0], rel=1e-14, abs=1e-15)
    assert col_large.state['A'][0] == pytest.approx(math.exp(-200.0 * dt), rel=2e-2, abs=1e-6)


@pytest.mark.parametrize('backend', _BACKENDS)
@pytest.mark.parametrize('divisor', [24, 288])
def test_max_step_endpoint_rounding_p3_caps(backend, divisor):
    """dt = 1/365 with max_step = dt/24 or dt/288 must not trip endpoint rounding underflow."""
    dt = 1.0 / 365.0
    ms = dt / divisor
    col = Column.from_grid(np.linspace(0.0, 1.0, 5), 1.0, dt, streaming=True,
                           ode_method='batched_stiff', coupling='monolithic',
                           reaction_backend=backend, max_step=ms, porosity=0.8)
    col.add_species('A', D=1.0, init_conc=1.0, phase='aqueous', top=Fixed(1.0), bottom=NoFlux())
    for step_i in range(3):
        rep = col.step(dt)
        assert rep.monolithic_solver_stats.accepted_steps >= divisor
        assert rep.monolithic_solver_stats.max_step_taken <= ms * (1.0 + 1e-12)
        np.testing.assert_allclose(col.state['A'], 1.0, rtol=1e-12, atol=1e-12)
        assert rep.t1 == pytest.approx((step_i + 1) * dt)


@pytest.mark.parametrize('backend', _BACKENDS)
def test_max_step_non_integral_ratio_splits_remaining_half(backend):
    """When remaining lies in (max_step, 1.5 * max_step) at h >= max_step, step splits into 0.5 * remaining."""
    dt = 0.01
    ms = dt / 2.3  # step 1 takes ms -> remaining = 1.3 * ms -> two equal steps of 0.65 * ms
    col = Column.from_grid(np.linspace(0.0, 1.0, 5), 0.1, dt, streaming=True,
                           ode_method='batched_stiff', coupling='monolithic',
                           reaction_backend=backend, max_step=ms, porosity=0.8)
    col.add_species('A', D=1.0, init_conc=1.0, phase='aqueous', top=Fixed(1.0), bottom=NoFlux())
    rep = col.step(dt)
    st = rep.monolithic_solver_stats
    assert st.accepted_steps == 3
    assert st.max_step_taken == pytest.approx(ms, rel=1e-12)
    assert st.min_step == pytest.approx(0.5 * (dt - ms), rel=1e-12)
    assert rep.t1 == pytest.approx(dt)


def test_multiblock_scc_compiled_vs_banded_and_bordered():
    """Multi-species SCC blocks + upstream singleton match dense solve across banded and compiled solvers."""
    rng = np.random.default_rng(77)
    N = 8
    S_tot = 7
    ph_row = 6
    active_idx = np.array([0, 1, 2, 3, 4, 5], dtype=np.int64)
    S_act = len(active_idx)
    h = 0.04
    # Upstream singleton {0} -> block1 {1, 2} -> block2 {3, 4}, plus isolated singleton {5}
    jac_keys = [
        (0, 0),
        (1, 0), (1, 1), (1, 2), (2, 1), (2, 2),
        (3, 2), (3, 3), (3, 4), (4, 3), (4, 4),
        (5, 5),
    ]
    J_chem = np.zeros((N, S_tot, S_tot), dtype=np.float64)
    for n in range(N):
        for r, c in jac_keys:
            J_chem[n, r, c] = rng.normal(scale=1.5)
        for s in active_idx:
            J_chem[n, s, s] -= 4.0
    diag_t = -rng.uniform(0.5, 2.0, size=(S_tot, N))
    sub_t = rng.uniform(0.1, 0.5, size=(S_tot, N - 1))
    sup_t = rng.uniform(0.1, 0.5, size=(S_tot, N - 1))
    pinned = np.zeros((S_tot, N), dtype=np.bool_)
    pinned[ph_row, :] = True
    pinned[1, 0] = True
    pinned[3, -1] = True

    M = _dense_block_tridiag(S_tot, N, active_idx, J_chem, diag_t, sub_t, sup_t, pinned, h)
    n_unk = N * S_act
    rhs = np.zeros((N, S_tot), dtype=np.float64)
    rhs[:, active_idx] = rng.normal(size=(N, S_act))
    rhs[pinned.T] = 0.0
    x_ref = np.linalg.solve(M, rhs[:, active_idx].ravel()).reshape(N, S_act)

    banded = _monolithic.BandedLinearSolver(S_tot, N, active_idx, diag_t, sub_t, sup_t, pinned)
    assert banded.factor(J_chem, h)
    x_b = banded.solve(rhs)
    np.testing.assert_allclose(x_b[:, active_idx], x_ref, rtol=1e-13, atol=1e-13)

    m = 4
    B_3d = np.zeros((N, S_tot, m), dtype=np.float64)
    B_3d[:, active_idx, :] = rng.normal(size=(N, S_act, m))
    B_3d[pinned.T, :] = 0.0
    C_3d = np.zeros((m, N, S_tot), dtype=np.float64)
    C_3d[:, :, active_idx] = rng.normal(size=(m, N, S_act))
    Dz = np.eye(m) * 8.0 + rng.normal(scale=0.3, size=(m, m))
    rhs_z = rng.normal(size=(m,))
    full_mat = np.block([
        [M, B_3d[:, active_idx, :].reshape(n_unk, m)],
        [C_3d[:, :, active_idx].reshape(m, n_unk), Dz],
    ])
    sol_ref = np.linalg.solve(full_mat, np.concatenate([rhs[:, active_idx].ravel(), rhs_z]))
    assert banded.factor_bordered(B_3d, C_3d, Dz)
    xb2, zb2 = banded.solve_bordered(rhs, rhs_z)
    np.testing.assert_allclose(xb2[:, active_idx], sol_ref[:n_unk].reshape(N, S_act), rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(zb2, sol_ref[n_unk:], rtol=1e-12, atol=1e-13)

    if _HAS_NUMBA:
        plan = _monolithic.build_scc_plan(active_idx, jac_keys)
        assert sorted(plan.comp_sizes.tolist()) == [1, 1, 2, 2]
        comp = _monolithic.CompiledBlockSolver(plan, S_tot, N, diag_t, sub_t, sup_t, pinned)
        assert comp.factor(J_chem, h)
        x_c = comp.solve(rhs)
        np.testing.assert_allclose(x_c[:, active_idx], x_b[:, active_idx], rtol=1e-13, atol=1e-13)
        assert comp.factor_bordered(B_3d, C_3d, Dz)
        xc2, zc2 = comp.solve_bordered(rhs, rhs_z)
        np.testing.assert_allclose(xc2[:, active_idx], xb2[:, active_idx], rtol=1e-12, atol=1e-13)
        np.testing.assert_allclose(zc2, zb2, rtol=1e-12, atol=1e-13)


@pytest.mark.skipif(not _HAS_NUMBA, reason='Numba not installed')
def test_multiblock_scc_column_step_parity():
    """Column with two disjoint 2x2 reversible SCC blocks matches across NumPy and compiled backends."""
    x = np.linspace(0.0, 1.0, 6)
    dt = 0.02

    def _run(backend):
        col = Column.from_grid(x, 0.2, dt, streaming=True, ode_method='batched_stiff',
                               coupling='monolithic', reaction_backend=backend,
                               porosity=0.8, rtol=1e-6, atol=1e-10)
        for nm, ic in (('S', 1.0), ('A1', 0.8), ('A2', 0.2), ('B1', 0.6), ('B2', 0.1)):
            col.add_species(nm, D=10.0, init_conc=ic, phase='aqueous', top=Fixed(ic), bottom=NoFlux())
        col.constants.update(k0=2.0, kf1=5.0, kr1=3.0, kf2=4.0, kr2=2.0, kc=1.5)
        col.add_reaction('r0', 'S -> A1', 'k0 * S')
        col.add_reaction('r1f', 'A1 -> A2', 'kf1 * A1')
        col.add_reaction('r1r', 'A2 -> A1', 'kr1 * A2')
        col.add_reaction('rc', 'A2 -> B1', 'kc * A2')
        col.add_reaction('r2f', 'B1 -> B2', 'kf2 * B1')
        col.add_reaction('r2r', 'B2 -> B1', 'kr2 * B2')
        col.step(dt)
        return col

    c_np = _run('numpy')
    c_cp = _run('compiled')
    for nm in ('S', 'A1', 'A2', 'B1', 'B2'):
        np.testing.assert_allclose(c_cp.state[nm], c_np.state[nm], rtol=1e-7, atol=1e-11)


def _compiled_monolithic_module(col):
    snap = col._reaction_setup_snapshot()
    snap._expression_check()
    _, prog, _ = snap._batched_program(snap._negative_policies())
    consts = snap._reaction_constants()
    low = reaction_lowering.lower(prog, tuple(snap.species), include_rates=True)
    numba = reaction_backend._import_numba()
    run, _, _ = reaction_backend._monolithic_dispatcher(numba, low)
    mod = sys.modules[run.__module__]
    P, PG = reaction_backend._live_params(snap, low, consts, snap.N)
    return snap, prog, consts, mod, np.ascontiguousarray(P.T), np.ascontiguousarray(PG.T)


@pytest.mark.skipif(not _HAS_NUMBA, reason='Numba not installed')
def test_compiled_lowered_rates_jvp_and_lazy_guards():
    """D-6 / M9 compiled: production compiled _rates_jvp and _rhs_rates match NumPy incl. pH & guards."""
    x = np.linspace(0.0, 1.0, 6)
    col = Column.from_grid(x, 0.1, 0.01, streaming=True, ode_method='batched_stiff',
                           coupling='monolithic', reaction_backend='compiled',
                           negative_policy='raise', porosity=0.8)
    col.add_species('A', D=5.0, init_conc=0.5, phase='aqueous', top=Fixed(0.5), bottom=NoFlux())
    col.add_species('B', D=5.0, init_conc=0.3, phase='aqueous', top=NoFlux(), bottom=NoFlux())
    col.constants.update(k1=10.0, k2=4.0, km=0.1)
    col.add_reaction('r_pow', 'A -> B', 'k1 * (A ** 0.5) / (km + B)')
    col.add_reaction('r_kink', 'B -> ', 'k2 * (A - B)')

    snap, prog, consts, mod, P_T, PG_T = _compiled_monolithic_module(col)
    nodes = np.arange(snap.N)
    Y = np.array([[0.5, 0.0, 0.2, 0.8, 0.0, 1.0],
                  [0.3, 0.0, 0.4, 0.2, 0.5, 0.1]], dtype=np.float64)
    V = np.array([[1.0, 1.0, -0.5, 0.2, 1.0, 0.3],
                  [-0.4, 1.0, 0.7, -0.1, 0.5, -0.2]], dtype=np.float64)
    R_np, dR_np = prog.rates_jvp(Y, V, consts, nodes)
    F_np = prog.rhs(Y, consts, nodes)
    R_lo = np.empty((2, snap.N), dtype=np.float64)
    dR_lo = np.empty((2, snap.N), dtype=np.float64)
    F_lo = np.empty((2, snap.N), dtype=np.float64)
    R_rr = np.empty((2, snap.N), dtype=np.float64)
    for n in range(snap.N):
        mod._rates_jvp(Y[:, n], V[:, n], P_T[n], PG_T[n], R_lo[:, n], dR_lo[:, n])
        mod._rhs_rates(Y[:, n], P_T[n], PG_T[n], F_lo[:, n], R_rr[:, n])
    np.testing.assert_allclose(R_lo, R_np, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(dR_lo, dR_np, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(F_lo, F_np, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(R_rr, R_np, rtol=1e-14, atol=1e-14)
    # Exact #155 kink at node 1 (A==0, B==0, V=[1, 1]): dR_kink = +4.0 * 1.0 + 0.0
    assert abs(dR_lo[1, 1] - 4.0) <= 1e-14
    # Parity with ReactionProgram on negative-floor and NaN inputs for both _rates_jvp and _rhs_rates
    for y_vec in (np.array([-0.1, 0.3]), np.array([np.nan, 0.3])):
        rn_bad, drn_bad = np.empty(2), np.empty(2)
        fn_bad, rrn_bad = np.empty(2), np.empty(2)
        mod._rates_jvp(y_vec, np.array([1.0, 1.0]), P_T[0], PG_T[0], rn_bad, drn_bad)
        mod._rhs_rates(y_vec, P_T[0], PG_T[0], fn_bad, rrn_bad)
        r_ref, dr_ref = prog.rates_jvp(y_vec[:, None], np.array([[1.0], [1.0]]), consts, np.array([0]))
        f_ref = prog.rhs(y_vec[:, None], consts, np.array([0]))
        np.testing.assert_allclose(rn_bad, r_ref[:, 0], rtol=1e-14, atol=1e-14, equal_nan=True)
        np.testing.assert_allclose(drn_bad, dr_ref[:, 0], rtol=1e-14, atol=1e-14, equal_nan=True)
        np.testing.assert_allclose(fn_bad, f_ref[:, 0], rtol=1e-14, atol=1e-14, equal_nan=True)
        np.testing.assert_allclose(rrn_bad, r_ref[:, 0], rtol=1e-14, atol=1e-14, equal_nan=True)
    assert np.isnan(rn_bad[0]) and np.isnan(drn_bad[0]) and np.isnan(fn_bad[0])

    # Implicit-pH compiled _rates_jvp parity (including pH/H tangent column)
    col_ph = Column.from_grid(np.linspace(0.0, 1.0, 4), 0.1, 0.01, streaming=True,
                              ode_method='batched_stiff', ph_coupling='implicit',
                              coupling='monolithic', reaction_backend='compiled', porosity=0.8)
    col_ph.add_species('A', D=5.0, init_conc=0.5, phase='aqueous', top=Fixed(0.5), bottom=NoFlux())
    col_ph.add_species('DIC', D=5.0, init_conc=1.5, phase='aqueous', top=Fixed(1.5), bottom=NoFlux())
    col_ph.add_species('Bg', D=5.0, init_conc=0.0, phase='aqueous', top=NoFlux(), bottom=NoFlux())
    col_ph.add_acid(['H2CO3', 'HCO3', 'CO3'], pKa=[6.3, 10.3], charge=0, total='DIC')
    col_ph.add_background_charge('Bg')
    col_ph.constants['k_ph'] = 2.0
    col_ph.add_reaction('r_ph', 'A -> ', 'k_ph * A * H2CO3 / (1e-6 + HCO3)')
    col_ph._refresh_implicit_ph_bindings()
    snap_p, prog_p, consts_p, mod_p, Pp_T, PGp_T = _compiled_monolithic_module(col_ph)
    S_p = len(snap_p.species)
    Y_p = np.asarray([snap_p.profiles[nm] for nm in snap_p.species], dtype=np.float64)
    rng = np.random.default_rng(7)
    V_p = rng.normal(scale=0.1, size=(S_p, snap_p.N))
    Rp_np, dRp_np = prog_p.rates_jvp(Y_p, V_p, consts_p, np.arange(snap_p.N))
    Rp_lo, dRp_lo = np.empty_like(Rp_np), np.empty_like(dRp_np)
    for n in range(snap_p.N):
        mod_p._rates_jvp(Y_p[:, n], V_p[:, n], Pp_T[n], PGp_T[n], Rp_lo[:, n], dRp_lo[:, n])
    np.testing.assert_allclose(Rp_lo, Rp_np, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(dRp_lo, dRp_np, rtol=1e-13, atol=1e-14)


@pytest.mark.skipif(not _HAS_NUMBA, reason='Numba not installed')
def test_compiled_lazy_rhs_rates_guards():
    """Primal guarded where(log(B) > 0, ...) with zero-floored A exercises _lazy_rhs_rates_guards."""
    col_g = Column.from_grid(np.linspace(0.0, 1.0, 3), 0.1, 0.01, streaming=True,
                             ode_method='batched_stiff', coupling='monolithic',
                             reaction_backend='compiled', negative_policy='raise', porosity=1.0)
    col_g.add_species('A', theta=1.0, init_conc=1.0, mobile=False)
    col_g.add_species('B', theta=1.0, init_conc=np.array([2.0, 0.5, 2.0]), mobile=False,
                      negative_policy='allow')
    col_g.constants['kg'] = 1.5
    col_g.add_reaction('r_guard', 'A -> ', 'where(log(B) > 0.0, kg * A, 0.0)')
    snap_g, prog_g, consts_g, mod_g, Pg_T, PGg_T = _compiled_monolithic_module(col_g)
    Y_g = np.array([[1.0, 1.0, 1.0], [2.0, 0.5, -1.0]], dtype=np.float64)
    V_g = np.ones_like(Y_g)
    Fg_ref = prog_g.rhs(Y_g, consts_g, np.arange(snap_g.N))
    Rg_ref, dRg_ref = prog_g.rates_jvp(Y_g, V_g, consts_g, np.arange(snap_g.N))
    Fg_lo = np.empty((2, snap_g.N), dtype=np.float64)
    Rg_lo = np.empty((1, snap_g.N), dtype=np.float64)
    Rg_j = np.empty((1, snap_g.N), dtype=np.float64)
    dRg_j = np.empty((1, snap_g.N), dtype=np.float64)
    for n in range(snap_g.N):
        mod_g._rhs_rates(Y_g[:, n], Pg_T[n], PGg_T[n], Fg_lo[:, n], Rg_lo[:, n])
        mod_g._rates_jvp(Y_g[:, n], V_g[:, n], Pg_T[n], PGg_T[n], Rg_j[:, n], dRg_j[:, n])
    np.testing.assert_allclose(Fg_lo, Fg_ref, rtol=1e-14, atol=1e-14, equal_nan=True)
    np.testing.assert_allclose(Rg_lo, Rg_ref, rtol=1e-14, atol=1e-14, equal_nan=True)
    np.testing.assert_allclose(Rg_j, Rg_ref, rtol=1e-14, atol=1e-14, equal_nan=True)
    np.testing.assert_allclose(dRg_j, dRg_ref, rtol=1e-14, atol=1e-14, equal_nan=True)
    assert Fg_lo[0, 0] == pytest.approx(-1.5) and Fg_lo[0, 1] == 0.0
    assert np.isnan(Fg_lo[0, 2]) and np.isnan(Rg_lo[0, 2]) and np.isnan(dRg_j[0, 2])


@pytest.mark.parametrize('m_border', [1, 13])
def test_phase_b_bordered_schur_solvers(m_border):
    """Spec Section 12: factor_bordered/solve_bordered on BandedLinearSolver and CompiledBlockSolver <= 1e-13."""
    rng = np.random.default_rng(123 + m_border)
    N = 10
    S_tot = 6
    ph_row = 5
    active_idx = np.array([0, 1, 2, 3, 4], dtype=np.int64)
    S_act = len(active_idx)
    h = 0.05

    # SCC structure: {0, 1, 2} cyclic core, {3} sink reading 0, {4} isolated
    jac_keys = [
        (0, 0), (0, 1), (1, 2), (2, 0), (1, 1), (2, 2),
        (3, 0), (3, 3), (4, 4),
    ]
    J_chem = np.zeros((N, S_tot, S_tot), dtype=np.float64)
    for n in range(N):
        for r, c in jac_keys:
            J_chem[n, r, c] = rng.normal(scale=2.0)
        for s in active_idx:
            J_chem[n, s, s] -= 5.0
    diag_t = -rng.uniform(0.5, 2.0, size=(S_tot, N))
    sub_t = rng.uniform(0.1, 0.5, size=(S_tot, N - 1))
    sup_t = rng.uniform(0.1, 0.5, size=(S_tot, N - 1))
    pinned = np.zeros((S_tot, N), dtype=np.bool_)
    pinned[ph_row, :] = True
    pinned[0, 0] = True
    pinned[4, -1] = True

    M = _dense_block_tridiag(S_tot, N, active_idx, J_chem, diag_t, sub_t, sup_t, pinned, h)
    n_unk = N * S_act
    B_3d = np.zeros((N, S_tot, m_border), dtype=np.float64)
    B_3d[:, active_idx, :] = rng.normal(size=(N, S_act, m_border))
    B_3d[pinned.T, :] = 0.0
    C_3d = np.zeros((m_border, N, S_tot), dtype=np.float64)
    C_3d[:, :, active_idx] = rng.normal(size=(m_border, N, S_act))
    B = B_3d[:, active_idx, :].reshape(n_unk, m_border)
    C = C_3d[:, :, active_idx].reshape(m_border, n_unk)
    Dz = np.eye(m_border) * 10.0 + rng.normal(scale=0.5, size=(m_border, m_border))
    full_mat = np.block([[M, B], [C, Dz]])
    rhs_full = np.zeros((N, S_tot), dtype=np.float64)
    rhs_full[:, active_idx] = rng.normal(size=(N, S_act))
    rhs_full[pinned.T] = 0.0
    rhs_z = rng.normal(size=(m_border,))

    rhs_vec = np.concatenate([rhs_full[:, active_idx].ravel(), rhs_z])
    sol_ref = np.linalg.solve(full_mat, rhs_vec)
    x_ref = sol_ref[:n_unk].reshape(N, S_act)
    z_ref = sol_ref[n_unk:]

    # 1. NumPy BandedLinearSolver
    banded = _monolithic.BandedLinearSolver(S_tot, N, active_idx, diag_t, sub_t, sup_t, pinned)
    assert banded.factor(J_chem, h)
    assert banded.factor_bordered(B_3d, C_3d, Dz)
    x_b, z_b = banded.solve_bordered(rhs_full, rhs_z)
    sol_b = np.concatenate([x_b[:, active_idx].ravel(), z_b])
    relres_b = np.linalg.norm(full_mat @ sol_b - rhs_vec) / np.linalg.norm(rhs_vec)
    assert relres_b <= 1e-13
    np.testing.assert_allclose(x_b[:, active_idx], x_ref, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(z_b, z_ref, rtol=1e-12, atol=1e-13)
    # Refactor must clear stale Schur state; failed factor() must invalidate solve/bordered calls
    assert banded.factor(J_chem, h * 0.5)
    with pytest.raises(RuntimeError, match='factor_bordered'):
        banded.solve_bordered(rhs_full, rhs_z)
    J_bad = J_chem.copy()
    J_bad[1, 0, 0] = np.nan
    assert not banded.factor(J_bad, h)
    with pytest.raises(RuntimeError, match='factor'):
        banded.solve(rhs_full)
    with pytest.raises(RuntimeError, match='factor'):
        banded.factor_bordered(B_3d, C_3d, Dz)
    with pytest.raises(RuntimeError, match='factor_bordered'):
        banded.solve_bordered(rhs_full, rhs_z)

    # 2. CompiledBlockSolver (pure-Numba SCC block-Thomas + batched multi-RHS Schur)
    if _HAS_NUMBA:
        plan = _monolithic.build_scc_plan(active_idx, jac_keys)
        assert sorted(plan.comp_sizes.tolist()) == [1, 1, 3]
        comp = _monolithic.CompiledBlockSolver(plan, S_tot, N, diag_t, sub_t, sup_t, pinned)
        assert comp.factor(J_chem, h)
        assert comp.factor_bordered(B_3d, C_3d, Dz)
        x_c, z_c = comp.solve_bordered(rhs_full, rhs_z)
        sol_c = np.concatenate([x_c[:, active_idx].ravel(), z_c])
        relres_c = np.linalg.norm(full_mat @ sol_c - rhs_vec) / np.linalg.norm(rhs_vec)
        assert relres_c <= 1e-13
        np.testing.assert_allclose(x_c[:, active_idx], x_ref, rtol=1e-12, atol=1e-13)
        np.testing.assert_allclose(z_c, z_ref, rtol=1e-12, atol=1e-13)
        assert comp.factor(J_chem, h * 0.5)
        with pytest.raises(RuntimeError, match='factor_bordered'):
            comp.solve_bordered(rhs_full, rhs_z)
        assert not comp.factor(J_bad, h)
        with pytest.raises(RuntimeError, match='factor'):
            comp.solve(rhs_full)
        with pytest.raises(RuntimeError, match='factor'):
            comp.factor_bordered(B_3d, C_3d, Dz)
        with pytest.raises(RuntimeError, match='factor_bordered'):
            comp.solve_bordered(rhs_full, rhs_z)


@pytest.mark.parametrize('grid_mode', ['uniform', 'stretched'])
def test_monolithic_transport_operator_matches_split_operator(grid_mode):
    """Independent parity: build_transport spatial operator matches Column's split transport matrix."""
    dt = 0.01
    if grid_mode == 'uniform':
        col_sp = Column(1.0, 0.1, 0.1, dt, streaming=False, time_weight=1.0, porosity=0.8)
        col_mn = Column(1.0, 0.1, 0.1, dt, streaming=True, ode_method='batched_stiff',
                        coupling='monolithic', porosity=0.8)
    else:
        grid = stretched_grid(1.0, 0.05, 0.2)
        col_sp = Column.from_grid(grid, 0.1, dt, streaming=False, time_weight=1.0, porosity=0.8)
        col_mn = Column.from_grid(grid, 0.1, dt, streaming=True, ode_method='batched_stiff',
                                  coupling='monolithic', porosity=0.8)
    for col in (col_sp, col_mn):
        col.add_species('A', D=2.0, w=0.5, init_conc=0.3, phase='aqueous',
                        top=Fixed(1.0), bottom=NoFlux())
        col.add_nonlocal_exchange('A', 3.0, c0=1.2)
    col_sp.pre_run_methods()
    c0 = col_sp.species['A']['concentration'][:, 0].copy()
    col_sp.transport_integrate(1)
    c1 = col_sp.species['A']['concentration'][:, 1]
    col_mn.step(dt)
    tr = _monolithic.build_transport(col_mn, dt)
    mono_rhs = _monolithic._numpy_transport_rhs(tr, c1[None, :])[0]
    split_rhs = (c1 - c0) / dt
    np.testing.assert_allclose(mono_rhs[1:], split_rhs[1:], rtol=1e-13, atol=1e-12)
    assert mono_rhs[0] == 0.0


@pytest.mark.skipif(not _HAS_NUMBA, reason='Numba not installed')
def test_monolithic_cache_key_includes_rodas3_tableau(monkeypatch):
    """Monolithic dispatcher cache key changes when Rodas3 tableau constants change."""
    col = Column(1.0, 0.2, 0.1, 0.01, streaming=True, ode_method='batched_stiff',
                 coupling='monolithic', porosity=0.8)
    col.add_species('A', D=1.0, init_conc=1.0, phase='aqueous', top=Fixed(1.0), bottom=NoFlux())
    col.constants['k'] = 1.0
    col.add_reaction('decay', 'A -> ', 'k * A')
    snap = col._reaction_setup_snapshot()
    snap._expression_check()
    _, prog, _ = snap._batched_program(snap._negative_policies())
    low = reaction_lowering.lower(prog, tuple(snap.species), include_rates=True)

    sentinel = object()
    monkeypatch.setattr(reaction_backend, '_MONO_CACHE', reaction_backend.OrderedDict())
    monkeypatch.setattr(reaction_backend, '_compile_monolithic_cached',
                        lambda *args, **kwargs: (sentinel, False))
    _, key1, _ = reaction_backend._monolithic_dispatcher(None, low)
    monkeypatch.setattr(_monolithic, 'GAMMA', _monolithic.GAMMA + 1e-6)
    _, key2, _ = reaction_backend._monolithic_dispatcher(None, low)
    assert key1 != key2


def _r4_coupled_problem(seed=101):
    """Small 2-SCC coupled problem (upstream singleton 0 -> 2x2 block {1, 2}) for R4 LA tests."""
    rng = np.random.default_rng(seed)
    N, S_tot = 6, 3
    active_idx = np.array([0, 1, 2], dtype=np.int64)
    jac_keys = [(0, 0), (1, 0), (1, 1), (1, 2), (2, 1), (2, 2)]
    J_chem = np.zeros((N, S_tot, S_tot), dtype=np.float64)
    for n in range(N):
        for r, c in jac_keys:
            J_chem[n, r, c] = rng.normal(scale=1.5)
        for s in range(S_tot):
            J_chem[n, s, s] -= 4.0
    diag_t = -rng.uniform(0.5, 2.0, size=(S_tot, N))
    sub_t = rng.uniform(0.1, 0.5, size=(S_tot, N - 1))
    sup_t = rng.uniform(0.1, 0.5, size=(S_tot, N - 1))
    pinned = np.zeros((S_tot, N), dtype=np.bool_)
    pinned[0, 0] = True
    rhs = rng.normal(size=(N, S_tot))
    rhs[pinned.T] = 0.0
    return N, S_tot, active_idx, jac_keys, J_chem, diag_t, sub_t, sup_t, pinned, rhs


@pytest.mark.skipif(not _HAS_NUMBA, reason='Numba not installed')
def test_compiled_block_solver_factor_copies_jchem():
    """R4-L2a: mutating J_chem in place after factor() must not alter solve()."""
    N, S_tot, active_idx, jac_keys, J_chem, diag_t, sub_t, sup_t, pinned, rhs = _r4_coupled_problem(101)
    plan = _monolithic.build_scc_plan(active_idx, jac_keys)
    solver = _monolithic.CompiledBlockSolver(plan, S_tot, N, diag_t, sub_t, sup_t, pinned)
    assert solver.factor(J_chem, 0.05)
    x_before = solver.solve(rhs)
    J_chem[:, 1, 0] += 50.0
    x_after = solver.solve(rhs)
    np.testing.assert_array_equal(x_after, x_before)


@pytest.mark.parametrize('backend', _BACKENDS)
def test_factor_bordered_copies_c(backend):
    """R4-L2b: mutating C in place after factor_bordered() must not alter solve_bordered()."""
    N, S_tot, active_idx, jac_keys, J_chem, diag_t, sub_t, sup_t, pinned, rhs = _r4_coupled_problem(102)
    rng = np.random.default_rng(102)
    m = 2
    B = rng.normal(size=(N, S_tot, m))
    B[pinned.T, :] = 0.0
    C = rng.normal(size=(m, N, S_tot))
    Dz = np.eye(m) * 8.0 + rng.normal(scale=0.2, size=(m, m))
    rhs_z = rng.normal(size=(m,))
    if backend == 'compiled':
        plan = _monolithic.build_scc_plan(active_idx, jac_keys)
        solver = _monolithic.CompiledBlockSolver(plan, S_tot, N, diag_t, sub_t, sup_t, pinned)
    else:
        solver = _monolithic.BandedLinearSolver(S_tot, N, active_idx, diag_t, sub_t, sup_t, pinned)
    assert solver.factor(J_chem, 0.05)
    assert solver.factor_bordered(B, C, Dz)
    x0, z0 = solver.solve_bordered(rhs, rhs_z)
    C += 25.0
    x1, z1 = solver.solve_bordered(rhs, rhs_z)
    np.testing.assert_array_equal(x1, x0)
    np.testing.assert_array_equal(z1, z0)


@pytest.mark.skipif(not _HAS_NUMBA, reason='Numba not installed')
def test_compiled_block_solver_update_transport():
    """R4-L2c: CompiledBlockSolver.update_transport copies, validates shapes, drops factors, matches fresh."""
    N, S_tot, active_idx, jac_keys, J_chem, diag_t, sub_t, sup_t, pinned, rhs = _r4_coupled_problem(103)
    plan = _monolithic.build_scc_plan(active_idx, jac_keys)
    solver = _monolithic.CompiledBlockSolver(plan, S_tot, N, diag_t, sub_t, sup_t, pinned)
    assert solver.factor(J_chem, 0.05)

    diag2 = diag_t * 1.7 - 0.3
    sub2 = sub_t * 0.6
    sup2 = sup_t * 1.4
    pin2 = pinned.copy()
    pin2[2, -1] = True
    rhs2 = rhs.copy()
    rhs2[pin2.T] = 0.0

    with pytest.raises(ValueError, match='shape'):
        solver.update_transport(diag2[:, :-1], sub2, sup2, pin2)
    with pytest.raises(ValueError, match='shape'):
        solver.update_transport(diag2, sub2[:, :-1], sup2, pin2)
    with pytest.raises(ValueError, match='shape'):
        solver.update_transport(diag2, sub2, sup2, pin2[:, :-1])

    diag2_orig = diag2.copy()
    sub2_orig = sub2.copy()
    sup2_orig = sup2.copy()
    pin2_orig = pin2.copy()
    solver.update_transport(diag2, sub2, sup2, pin2)
    with pytest.raises(RuntimeError, match='factor'):
        solver.solve(rhs2)
    # Mutating caller arrays after update_transport must not affect the solver
    diag2[:] = np.nan
    sub2[:] = np.nan
    sup2[:] = np.nan
    pin2[:] = False
    assert solver.factor(J_chem, 0.05)
    x_upd = solver.solve(rhs2)

    fresh = _monolithic.CompiledBlockSolver(plan, S_tot, N, diag2_orig, sub2_orig, sup2_orig, pin2_orig)
    assert fresh.factor(J_chem, 0.05)
    x_ref = fresh.solve(rhs2)
    np.testing.assert_array_equal(x_upd, x_ref)


@pytest.mark.skipif(not _HAS_NUMBA, reason='Numba not installed')
@pytest.mark.parametrize('bad_val', [np.nan, np.inf, -np.inf])
def test_lu_inplace_rejects_upper_nonfinite(bad_val):
    """R4-L3a: _lu_inplace returns False when U row k holds NaN/Inf with zero column below."""
    from porousmedialab import _monolithic_numba
    mat = np.array([[1.0, bad_val], [0.0, 1.0]], dtype=np.float64)
    piv = np.empty(2, dtype=np.int64)
    assert not _monolithic_numba._lu_inplace(mat, piv)


def _plain_lu(a, piv):
    """The elimination of _lu_inplace in plain Python. Returns False if singular."""
    size = len(a)
    for k in range(size):
        piv[k] = p = max(range(k, size), key=lambda i: abs(a[i][k]))
        if a[p][k] == 0.0:
            return False
        a[k], a[p] = a[p], a[k]
        inv = 1.0 / a[k][k]
        for i in range(k + 1, size):
            a[i][k] = mult = a[i][k] * inv
            for j in range(k + 1, size) if mult != 0.0 else ():
                a[i][j] -= mult * a[k][j]
    return True


@pytest.mark.skipif(not _HAS_NUMBA, reason='Numba not installed')
@pytest.mark.parametrize('kind', ['full', 'zeros', 'singular'])
def test_lu_inplace_gives_the_bits_of_a_plain_elimination(kind):
    from porousmedialab import _monolithic_numba
    rng = np.random.default_rng(30)
    swaps = zeros = 0
    for size in range(1, 13):
        for _ in range(5):
            mat = rng.normal(size=(size, size)) * 10.0 ** rng.integers(-6, 7, (size, size))
            if kind == 'zeros':
                mat[rng.random((size, size)) < 0.4] = 0.0
                mat[np.arange(size), np.arange(size)] = 1.0 + rng.random(size)
            elif kind == 'singular':
                mat[:, rng.integers(size)] = 0.0
            plain, plain_piv = mat.tolist(), [-1] * size
            piv = np.full(size, -1, dtype=np.int64)
            regular = _plain_lu(plain, plain_piv)
            assert _monolithic_numba._lu_inplace(mat, piv) == regular == (kind != 'singular')
            assert mat.tobytes() == np.array(plain).tobytes()
            assert piv.tolist() == plain_piv
            swaps += sum(p > k for k, p in enumerate(plain_piv))
            zeros += np.count_nonzero(np.tril(mat, -1) == 0.0) - size * (size + 1) // 2
    assert swaps > 0
    assert kind != 'zeros' or zeros > 0


@pytest.mark.parametrize('backend', _BACKENDS)
def test_factor_bordered_rejects_upper_nonfinite_dz(backend):
    """R4-L3a: factor_bordered with zero C and upper-triangular NaN in Dz returns False on both backends."""
    N, S_tot, active_idx, jac_keys, J_chem, diag_t, sub_t, sup_t, pinned, _ = _r4_coupled_problem(104)
    B = np.zeros((N, S_tot, 2), dtype=np.float64)
    C = np.zeros((2, N, S_tot), dtype=np.float64)
    Dz = np.array([[1.0, np.nan], [0.0, 1.0]], dtype=np.float64)
    if backend == 'compiled':
        plan = _monolithic.build_scc_plan(active_idx, jac_keys)
        solver = _monolithic.CompiledBlockSolver(plan, S_tot, N, diag_t, sub_t, sup_t, pinned)
    else:
        solver = _monolithic.BandedLinearSolver(S_tot, N, active_idx, diag_t, sub_t, sup_t, pinned)
    assert solver.factor(J_chem, 0.05)
    assert not solver.factor_bordered(B, C, Dz)


@pytest.mark.parametrize('backend', _BACKENDS)
def test_factor_block_rejects_nonfinite_up_blk(backend):
    """R4-L3b: 2-species core block with sup_t = NaN and sub_t = 0 returns False on both backends."""
    N, S_tot = 4, 2
    active_idx = np.array([0, 1], dtype=np.int64)
    jac_keys = [(0, 0), (0, 1), (1, 0), (1, 1)]
    J_chem = np.zeros((N, S_tot, S_tot), dtype=np.float64)
    for n in range(N):
        J_chem[n] = np.array([[-2.0, 0.5], [0.4, -3.0]])
    diag_t = -np.ones((S_tot, N), dtype=np.float64)
    sub_t = np.zeros((S_tot, N - 1), dtype=np.float64)
    sup_t = np.zeros((S_tot, N - 1), dtype=np.float64)
    sup_t[0, 1] = np.nan
    pinned = np.zeros((S_tot, N), dtype=np.bool_)
    if backend == 'compiled':
        plan = _monolithic.build_scc_plan(active_idx, jac_keys)
        solver = _monolithic.CompiledBlockSolver(plan, S_tot, N, diag_t, sub_t, sup_t, pinned)
    else:
        solver = _monolithic.BandedLinearSolver(S_tot, N, active_idx, diag_t, sub_t, sup_t, pinned)
    assert not solver.factor(J_chem, 0.05)


@pytest.mark.skipif(not _HAS_NUMBA, reason='Numba not installed')
def test_compiled_block_solver_update_transport_shape_mismatch():
    """CompiledBlockSolver.update_transport rejects mismatched transport array shapes."""
    S_tot, N = 2, 4
    active_idx = np.arange(S_tot, dtype=np.int64)
    plan = _monolithic.build_scc_plan(active_idx, [(0, 0), (0, 1), (1, 0), (1, 1)])
    diag_t = np.full((S_tot, N), -1.0)
    sub_t = np.full((S_tot, N - 1), 0.5)
    sup_t = np.full((S_tot, N - 1), 0.5)
    pinned = np.zeros((S_tot, N), dtype=np.bool_)
    solver = _monolithic.CompiledBlockSolver(plan, S_tot, N, diag_t, sub_t, sup_t, pinned)

    with pytest.raises(ValueError, match='shape'):
        solver.update_transport(diag_t, sub_t, np.zeros((S_tot, N)), pinned)
    with pytest.raises(ValueError, match='shape'):
        solver.update_transport(np.zeros((S_tot, N + 1)), sub_t, sup_t, pinned)
    with pytest.raises(ValueError, match='shape'):
        solver.update_transport(diag_t, np.zeros((S_tot, N)), sup_t, pinned)
    with pytest.raises(ValueError, match='shape'):
        solver.update_transport(diag_t, sub_t, sup_t, np.zeros((S_tot, N + 1), dtype=np.bool_))


def test_positivity_floor_clamps_to_ten_atol():
    """positivity_floor clamps base to -min(ntol, 10*atol) when negative_tol > 10*atol."""
    col = Column(1.0, 0.25, 0.1, 0.01, streaming=True, ode_method='batched_stiff',
                 coupling='monolithic', negative_policy='raise', negative_tol=1e-2,
                 atol=1e-6, porosity=0.8)
    col.add_species('A', D=1.0, init_conc=0.5, phase='aqueous', top=Fixed(0.5), bottom=NoFlux())
    tr = _monolithic.build_transport(col, 0.01)
    Y0 = np.asarray([col.profiles['A']], dtype=np.float64)
    floor, commit_floor, ntols = _monolithic.positivity_floor(col, tr, Y0, col._negative_policies())
    assert ntols[0] == pytest.approx(1e-2)
    assert floor[0] == pytest.approx(-1e-5)
    assert commit_floor[0] == pytest.approx(-1e-5)


@pytest.mark.skipif(not _HAS_NUMBA, reason='Numba not installed')
def test_implicit_ph_upstream_scc_compiled_parity():
    """Compiled vs NumPy step parity when pH-dependent rate drives IFT upstream SCC coupling."""
    x = np.linspace(0.0, 1.0, 6)
    dt = 0.01

    def _run(backend):
        col = Column.from_grid(x, 0.1, dt, streaming=True, ode_method='batched_stiff',
                               ph_coupling='implicit', coupling='monolithic',
                               reaction_backend=backend, porosity=0.8, rtol=1e-6, atol=1e-10)
        col.add_species('DIC', D=10.0, init_conc=1.2, phase='aqueous', top=Fixed(1.5), bottom=NoFlux())
        col.add_species('Bg', D=10.0, init_conc=0.2, phase='aqueous', top=Fixed(0.2), bottom=NoFlux(),
                        negative_policy='allow')
        col.add_species('S', D=5.0, init_conc=0.4, phase='aqueous', top=Fixed(0.4), bottom=NoFlux())
        col.add_acid(['H2CO3', 'HCO3', 'CO3'], pKa=[6.3, 10.3], charge=0, total='DIC')
        col.add_background_charge('Bg')
        col.constants.update(k_ph=5.0)
        # S depends on DIC/Bg via H2CO3 (implicit pH IFT), while DIC/Bg do not depend on S -> upstream SCC edge
        col.add_reaction('r_up', 'S -> ', 'k_ph * S * H2CO3 / (1e-6 + HCO3)')
        rep = col.step(dt)
        return col, rep

    c_np, r_np = _run('numpy')
    c_cp, r_cp = _run('compiled')
    for nm in ('DIC', 'Bg', 'S', 'pH'):
        np.testing.assert_allclose(c_cp.profiles[nm], c_np.profiles[nm], rtol=1e-6, atol=1e-10)
    assert r_cp.top_flux['S'] == pytest.approx(r_np.top_flux['S'], rel=1e-6, abs=1e-12)


@pytest.mark.parametrize('backend', _BACKENDS)
def test_warm_negative_dirichlet_and_zero_tol_negative_opening(backend):
    """Warm Fixed(-0.1) under raise fails; set_state negative opening + negative_tol=0.0 behaves."""
    col = Column(1.0, 0.25, 0.1, 0.01, streaming=True, ode_method='batched_stiff',
                 coupling='monolithic', reaction_backend=backend,
                 negative_policy='raise', negative_tol=1e-6, atol=1e-8, porosity=0.8)
    col.add_species('A', D=1.0, init_conc=0.5, phase='aqueous', top=Fixed(0.5), bottom=NoFlux())
    col.step(0.01)
    col.set_boundary('A', top=Fixed(-0.1))
    with pytest.raises(NegativeConcentrationError):
        col.step(0.01)

    col0 = Column(1.0, 0.25, 0.1, 0.01, streaming=True, ode_method='batched_stiff',
                  coupling='monolithic', reaction_backend=backend,
                  negative_policy='raise', negative_tol=0.0, atol=1e-8, porosity=0.8)
    col0.add_species('A', D=1.0, init_conc=0.5, phase='aqueous', top=Fixed(0.0), bottom=NoFlux())
    opening = np.array([0.0, -1e-4, 0.2, 0.2, 0.2], dtype=np.float64)
    col0.set_state({'A': opening})
    # Pure diffusion lifts node 1 well above 0 (to ~+0.025), so strict commit floor passes
    col0.step(0.01)
    assert col0.profiles['A'][1] > 0.01
    assert np.all(col0.profiles['A'] >= 0.0)


@pytest.mark.parametrize('backend', _BACKENDS)
def test_attempt_limit_reports_last_positivity_violation(backend):
    """MonolithicSolverError('attempt_limit') reports species/node of last positivity violation."""
    col = Column(1.0, 0.5, 0.1, 0.1, streaming=True, ode_method='batched_stiff',
                 coupling='monolithic', reaction_backend=backend,
                 negative_policy='raise', negative_tol=1e-8, atol=1e-2, rtol=1e-2,
                 ode_max_substeps=3, non_negative_rates=False, porosity=1.0)
    col.add_species('A', D=0.01, init_conc=0.0, phase='aqueous', top=NoFlux(), bottom=NoFlux())
    col.constants['k_sink'] = 10.0
    col.add_rate('drain', 'k_sink')
    col.dcdt['A'] = '-drain'
    with pytest.raises(MonolithicSolverError) as exc_info:
        col.step(0.1)
    assert exc_info.value.reason == 'attempt_limit'
    assert exc_info.value.species == 'A'
    assert exc_info.value.node == 0


@pytest.mark.parametrize('backend', _BACKENDS)
def test_time_dependent_rate_restart_determinism(backend):
    """TIME-dependent rate under monolithic is deterministic across checkpoint restart."""
    def _make():
        col = Column(1.0, 0.25, 0.2, 0.02, streaming=True, ode_method='batched_stiff',
                     coupling='monolithic', reaction_backend=backend,
                     porosity=0.8, rtol=1e-6, atol=1e-10)
        col.add_species('A', D=1.0, init_conc=1.0, phase='aqueous', top=Fixed(1.0), bottom=NoFlux())
        col.constants['k0'] = 2.0
        col.add_reaction('r_t', 'A -> ', 'k0 * (1.0 + TIME) * A')
        return col

    c_full = _make()
    c_full.step(0.02)
    c_full.step(0.02)
    c_full.step(0.02)

    c_split = _make()
    c_split.step(0.02)
    st = pickle.loads(pickle.dumps(c_split.get_state()))
    c_restored = _make()
    c_restored.set_state(st)
    c_restored.step(0.02)
    c_restored.step(0.02)
    np.testing.assert_array_equal(c_restored.profiles['A'], c_full.profiles['A'])


@pytest.mark.skipif(not _HAS_NUMBA, reason='Numba not installed')
def test_compiled_implicit_ph_raise_kink_where_lowering():
    """Combined ph_coupling='implicit' + negative_policy='raise' + #155 kink + lazy where()."""
    x = np.linspace(0.0, 1.0, 4)
    col = Column.from_grid(x, 0.1, 0.01, streaming=True, ode_method='batched_stiff',
                           ph_coupling='implicit', coupling='monolithic',
                           reaction_backend='compiled', negative_policy='raise',
                           porosity=0.8, rtol=1e-6, atol=1e-10)
    col.add_species('A', D=5.0, init_conc=0.5, phase='aqueous', top=Fixed(0.5), bottom=NoFlux())
    col.add_species('B', D=5.0, init_conc=0.2, phase='aqueous', top=Fixed(0.2), bottom=NoFlux())
    col.add_species('DIC', D=5.0, init_conc=1.5, phase='aqueous', top=Fixed(1.5), bottom=NoFlux())
    col.add_species('Bg', D=5.0, init_conc=0.0, phase='aqueous', top=NoFlux(), bottom=NoFlux(),
                    negative_policy='allow')
    col.add_acid(['H2CO3', 'HCO3', 'CO3'], pKa=[6.3, 10.3], charge=0, total='DIC')
    col.add_background_charge('Bg')
    col.constants.update(k1=3.0, k2=2.0)
    col.add_reaction('r_kink_ph', 'A -> B', 'k1 * (A - B) * (H2CO3 / (1e-6 + HCO3))')
    col.add_reaction('r_where_ph', 'B -> ', 'where(A > 0.1, k2 * B * HCO3, 0.0)')
    col._refresh_implicit_ph_bindings()
    snap, prog, consts, mod, P_T, PG_T = _compiled_monolithic_module(col)
    Y = np.asarray([snap.profiles[nm] for nm in snap.species], dtype=np.float64)
    Y[0, 1] = 0.2  # A == B kink at node 1
    Y[0, 2] = 0.05  # A <= 0.1 inactive where branch at node 2
    V = np.ones_like(Y)
    V[-1, :] = 0.0
    F_ref, J_ref = prog.rhs_jac(Y, consts, np.arange(snap.N))
    R_ref, dR_ref = prog.rates_jvp(Y, V, consts, np.arange(snap.N))
    S = len(snap.species)
    F_lo = np.empty((S, snap.N))
    J_lo = np.empty((snap.N, S, S))
    R_lo = np.empty_like(R_ref)
    dR_lo = np.empty_like(dR_ref)
    for n in range(snap.N):
        mod._rhs_jac(Y[:, n], P_T[n], PG_T[n], F_lo[:, n], J_lo[n])
        mod._rates_jvp(Y[:, n], V[:, n], P_T[n], PG_T[n], R_lo[:, n], dR_lo[:, n])
    np.testing.assert_allclose(F_lo[:-1], F_ref[:-1], rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(J_lo[:, :-1, :-1], J_ref[:, :-1, :-1], rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(R_lo, R_ref, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(dR_lo, dR_ref, rtol=1e-13, atol=1e-14)
