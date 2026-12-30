"""Pure-Numba block-Thomas, SCC, bordered Schur and Rodas3 monolithic kernels.

All JIT functions use only NumPy arrays and scalars (no ctypes or external C
function pointers) so Numba caches compiled machine code cleanly across
processes.
"""

import numpy as np
from numba import njit

from porousmedialab._monolithic import A as _A, B_VEC as _B, C as _C, GAMMA as _GAMMA, M_VEC as _M


_JIT_OPTS = dict(cache=True, error_model='numpy', nogil=True, fastmath=False)

# Rodas3 (Sandu et al., 1997), KPP form, derived from single source in _monolithic.
_C21 = _C[1][0]
_C31 = _C[2][0]
_C32 = _C[2][1]
_C41 = _C[3][0]
_C42 = _C[3][1]
_C43 = _C[3][2]
_A31 = _A[2][0]
_A41 = _A[3][0]
_A43 = _A[3][2]
_M1 = _M[0]
_M3 = _M[2]
_M4 = _M[3]
_B1 = _B[0]
_B2 = _B[1]
_B3 = _B[2]
_B4 = _B[3]
_B12 = _B1 + _B2
_CBAR_K0 = _B3 * _A31 + _B4 * _A41
_CBAR_K2 = _B4 * _A43


@njit(**_JIT_OPTS)
def _lu_pivot_row(a, k, size):
    p = k
    big = abs(a[k, k])
    for i in range(k + 1, size):
        mag = abs(a[i, k])
        if mag > big:
            big = mag
            p = i
    return p, big


@njit(**_JIT_OPTS)
def _lu_swap_rows(a, k, p, size):
    for j in range(size):
        tmp = a[k, j]
        a[k, j] = a[p, j]
        a[p, j] = tmp


@njit(inline='always', **_JIT_OPTS)
def _lu_row_finite(a, k, size):
    for j in range(k + 1, size):
        if not np.isfinite(a[k, j]):
            return False
    return True


@njit(**_JIT_OPTS)
def _lu_inplace(a, piv):
    """In-place dense LU factorization with partial pivoting; returns False if singular."""
    size = a.shape[0]
    for k in range(size):
        p, big = _lu_pivot_row(a, k, size)
        piv[k] = p
        if big == 0.0 or not np.isfinite(big):
            return False
        if p != k:
            _lu_swap_rows(a, k, p, size)
        if not _lu_row_finite(a, k, size):
            return False
        inv = 1.0 / a[k, k]
        for i in range(k + 1, size):
            mult = a[i, k] * inv
            a[i, k] = mult
            if mult != 0.0:
                # Unsigned columns skip the test for negative indices, so the loop vectorizes.
                for j in range(np.uint64(k + 1), np.uint64(size)):
                    a[i, j] -= mult * a[k, j]
    return True


@njit(**_JIT_OPTS)
def _lu_solve_vec(a, piv, b):
    """In-place solve A x = b using factors from _lu_inplace."""
    size = a.shape[0]
    for k in range(size):
        p = piv[k]
        if p != k:
            tmp = b[k]
            b[k] = b[p]
            b[p] = tmp
    for i in range(size):
        acc = b[i]
        for k in range(i):
            acc -= a[i, k] * b[k]
        b[i] = acc
    for i in range(size - 1, -1, -1):
        acc = b[i]
        for k in range(i + 1, size):
            acc -= a[i, k] * b[k]
        b[i] = acc / a[i, i]


@njit(**_JIT_OPTS)
def _lu_permute_mat(piv, B, size, ncols):
    for k in range(size):
        p = piv[k]
        if p != k:
            for j in range(ncols):
                tmp = B[k, j]
                B[k, j] = B[p, j]
                B[p, j] = tmp


@njit(**_JIT_OPTS)
def _lu_solve_mat(a, piv, B):
    """In-place multi-RHS solve A X = B where B is (S, m) row-major."""
    size = a.shape[0]
    ncols = B.shape[1]
    _lu_permute_mat(piv, B, size, ncols)
    for i in range(size):
        for k in range(i):
            mult = a[i, k]
            if mult != 0.0:
                for j in range(ncols):
                    B[i, j] -= mult * B[k, j]
    for i in range(size - 1, -1, -1):
        for k in range(i + 1, size):
            u = a[i, k]
            if u != 0.0:
                for j in range(ncols):
                    B[i, j] -= u * B[k, j]
        inv = 1.0 / a[i, i]
        for j in range(ncols):
            B[i, j] *= inv


@njit(**_JIT_OPTS)
def _factor_singleton(J_chem, diag_t, sub_t, sup_t, pinned, inv_hg, r, si, td_d, td_l, td_u):
    """Factor one scalar tridiagonal SCC singleton component."""
    N = J_chem.shape[0]
    for n in range(N):
        if pinned[r, n]:
            dn = inv_hg
            ln = 0.0
            un = 0.0
        else:
            dn = inv_hg - (J_chem[n, r, r] + diag_t[r, n])
            ln = -sub_t[r, n - 1] if n > 0 else 0.0
            un = -sup_t[r, n] if n < N - 1 else 0.0
        if n == 0:
            piv = dn
            mult = 0.0
        else:
            mult = ln / td_d[si, n - 1]
            piv = dn - mult * td_u[si, n - 1]
        if piv == 0.0 or not np.isfinite(piv):
            return False
        td_l[si, n] = mult
        td_d[si, n] = piv
        td_u[si, n] = un
    return True


@njit(**_JIT_OPTS)
def _fill_active_block_row(J_chem, diag_t, inv_hg, perm_y, start, s, n, i, ri, li, LU_n, G_prev):
    dt_i = diag_t[ri, n]
    use_prev = n > 0 and li != 0.0
    for j in range(s):
        rj = perm_y[start + j]
        val = (inv_hg - dt_i if i == j else 0.0) - J_chem[n, ri, rj]
        if use_prev:
            val -= li * G_prev[i, j]
        LU_n[i, j] = val


@njit(**_JIT_OPTS)
def _assemble_block_node(J_chem, diag_t, sub_t, sup_t, pinned, inv_hg,
                         perm_y, start, s, n, LU_n, G_prev, Lo_blk, Up_blk):
    """Assemble node n diagonal block (inv_hg*I - J_n - Lo_n * G_{n-1}) into LU_n."""
    N = J_chem.shape[0]
    for i in range(s):
        ri = perm_y[start + i]
        if pinned[ri, n]:
            Lo_blk[n, start + i] = 0.0
            Up_blk[n, start + i] = 0.0
            for j in range(s):
                LU_n[i, j] = inv_hg if i == j else 0.0
        else:
            li = -sub_t[ri, n - 1] if n > 0 else 0.0
            Lo_blk[n, start + i] = li
            Up_blk[n, start + i] = -sup_t[ri, n] if n < N - 1 else 0.0
            _fill_active_block_row(J_chem, diag_t, inv_hg, perm_y, start, s, n, i, ri, li, LU_n, G_prev)


@njit(inline='always', **_JIT_OPTS)
def _seed_upper_block(Up_blk, n, start, s, Gn):
    for i in range(s):
        up = Up_blk[n, start + i]
        if not np.isfinite(up):
            return False
        for j in range(s):
            Gn[i, j] = 0.0
        Gn[i, i] = up
    return True


@njit(**_JIT_OPTS)
def _factor_block(J_chem, diag_t, sub_t, sup_t, pinned, inv_hg,
                  perm_y, start, s, LU, G, P, Lo_blk, Up_blk):
    """Block-Thomas factorization of one multi-species SCC component."""
    N = J_chem.shape[0]
    for n in range(N):
        G_prev = G[n - 1] if n > 0 else G[0]
        _assemble_block_node(
            J_chem, diag_t, sub_t, sup_t, pinned, inv_hg,
            perm_y, start, s, n, LU[n], G_prev, Lo_blk, Up_blk,
        )
        if not _lu_inplace(LU[n], P[n]):
            return False
        if n < N - 1:
            Gn = G[n]
            if not _seed_upper_block(Up_blk, n, start, s, Gn):
                return False
            _lu_solve_mat(LU[n], P[n], Gn)
    return True


@njit(**_JIT_OPTS)
def scc_factor(J_chem, diag_t, sub_t, sup_t, pinned, inv_hg,
               perm_y, comp_starts, comp_sizes, blk_offsets, single_idx,
               LU_buf, G_buf, P_buf, td_d, td_l, td_u, Lo_blk, Up_blk):
    """Factor all SCC components of M = inv_hg * I - J."""
    N = J_chem.shape[0]
    n_comp = comp_sizes.shape[0]
    for c in range(n_comp):
        start = comp_starts[c]
        s = comp_sizes[c]
        if s == 1:
            if not _factor_singleton(
                J_chem, diag_t, sub_t, sup_t, pinned, inv_hg,
                perm_y[start], single_idx[c], td_d, td_l, td_u,
            ):
                return False
        else:
            off = N * blk_offsets[c]
            span = N * s * s
            LU = LU_buf[off:off + span].reshape((N, s, s))
            G = G_buf[off:off + span].reshape((N, s, s))
            P = P_buf[:, start:start + s]
            if not _factor_block(
                J_chem, diag_t, sub_t, sup_t, pinned, inv_hg,
                perm_y, start, s, LU, G, P, Lo_blk, Up_blk,
            ):
                return False
    return True


@njit(**_JIT_OPTS)
def _solve_singleton(td_d, td_l, td_u, si, x_perm, col):
    """Thomas solve for one singleton component in column `col` of x_perm."""
    N = x_perm.shape[0]
    for n in range(1, N):
        x_perm[n, col] -= td_l[si, n] * x_perm[n - 1, col]
    x_perm[N - 1, col] /= td_d[si, N - 1]
    for n in range(N - 2, -1, -1):
        x_perm[n, col] = (x_perm[n, col] - td_u[si, n] * x_perm[n + 1, col]) / td_d[si, n]


@njit(**_JIT_OPTS)
def _solve_block(LU, G, P, Lo_blk, start, s, x_perm):
    """Block-Thomas forward and backward sweeps for one multi-species component."""
    N = x_perm.shape[0]
    for n in range(N):
        if n > 0:
            for i in range(s):
                li = Lo_blk[n, start + i]
                if li != 0.0:
                    x_perm[n, start + i] -= li * x_perm[n - 1, start + i]
        _lu_solve_vec(LU[n], P[n], x_perm[n, start:start + s])
    for n in range(N - 2, -1, -1):
        Gn = G[n]
        for i in range(s):
            acc = 0.0
            for j in range(s):
                acc += Gn[i, j] * x_perm[n + 1, start + j]
            x_perm[n, start + i] -= acc


@njit(**_JIT_OPTS)
def _gather_comp_rhs(rhs, pinned, perm_y, start, s, x_perm):
    N = rhs.shape[0]
    for n in range(N):
        for i in range(s):
            r = perm_y[start + i]
            x_perm[n, start + i] = 0.0 if pinned[r, n] else rhs[n, r]


@njit(**_JIT_OPTS)
def _apply_upstream_rhs(J_chem, pinned, up_start, up_end, up_row_local, up_col_perm,
                        up_row_orig, up_col_orig, start, x_perm):
    N = x_perm.shape[0]
    for u in range(up_start, up_end):
        col_dst = start + up_row_local[u]
        col_src = up_col_perm[u]
        ro = up_row_orig[u]
        co = up_col_orig[u]
        for n in range(N):
            if not pinned[ro, n]:
                x_perm[n, col_dst] += J_chem[n, ro, co] * x_perm[n, col_src]


@njit(**_JIT_OPTS)
def _scatter_solution(perm_y, x_perm, x_out):
    N = x_perm.shape[0]
    S_act = perm_y.shape[0]
    x_out[:, :] = 0.0
    for n in range(N):
        for p in range(S_act):
            val = x_perm[n, p]
            if not np.isfinite(val):
                return False
            x_out[n, perm_y[p]] = val
    return True


@njit(inline='always', **_JIT_OPTS)
def _scc_solve_core(J_chem, pinned, perm_y, comp_starts, comp_sizes, blk_offsets, single_idx,
                    up_comp_starts, up_row_local, up_col_perm, up_row_orig, up_col_orig,
                    LU_buf, G_buf, P_buf, td_d, td_l, td_u, Lo_blk, x_perm, rhs):
    N = rhs.shape[0]
    n_comp = comp_sizes.shape[0]
    for c in range(n_comp):
        start = comp_starts[c]
        s = comp_sizes[c]
        _gather_comp_rhs(rhs, pinned, perm_y, start, s, x_perm)
        _apply_upstream_rhs(
            J_chem, pinned, up_comp_starts[c], up_comp_starts[c + 1],
            up_row_local, up_col_perm, up_row_orig, up_col_orig, start, x_perm)
        if s == 1:
            _solve_singleton(td_d, td_l, td_u, single_idx[c], x_perm, start)
        else:
            off = N * blk_offsets[c]
            span = N * s * s
            LU = LU_buf[off:off + span].reshape((N, s, s))
            G = G_buf[off:off + span].reshape((N, s, s))
            P = P_buf[:, start:start + s]
            _solve_block(LU, G, P, Lo_blk, start, s, x_perm)


@njit(**_JIT_OPTS)
def scc_solve(J_chem, pinned, perm_y, comp_starts, comp_sizes, blk_offsets, single_idx,
              up_comp_starts, up_row_local, up_col_perm, up_row_orig, up_col_orig,
              LU_buf, G_buf, P_buf, td_d, td_l, td_u, Lo_blk, x_perm, rhs, x_out):
    """Solve M x = rhs in SCC topological order; rhs and x_out have shape (N, S_tot)."""
    _scc_solve_core(
        J_chem, pinned, perm_y, comp_starts, comp_sizes, blk_offsets, single_idx,
        up_comp_starts, up_row_local, up_col_perm, up_row_orig, up_col_orig,
        LU_buf, G_buf, P_buf, td_d, td_l, td_u, Lo_blk, x_perm, rhs)
    return _scatter_solution(perm_y, x_perm, x_out)


@njit(**_JIT_OPTS)
def _solve_singleton_multi(td_d, td_l, td_u, si, W_perm, col):
    """Batched multi-RHS Thomas solve for one singleton component."""
    N = W_perm.shape[0]
    m = W_perm.shape[2]
    for n in range(1, N):
        mult = td_l[si, n]
        for k in range(m):
            W_perm[n, col, k] -= mult * W_perm[n - 1, col, k]
    inv_last = 1.0 / td_d[si, N - 1]
    for k in range(m):
        W_perm[N - 1, col, k] *= inv_last
    for n in range(N - 2, -1, -1):
        un = td_u[si, n]
        inv_d = 1.0 / td_d[si, n]
        for k in range(m):
            W_perm[n, col, k] = (W_perm[n, col, k] - un * W_perm[n + 1, col, k]) * inv_d


@njit(**_JIT_OPTS)
def _forward_block_multi(LU, P, Lo_blk, start, s, W_perm, buf):
    N = W_perm.shape[0]
    m = W_perm.shape[2]
    for n in range(N):
        for i in range(s):
            li = Lo_blk[n, start + i] if n > 0 else 0.0
            if li != 0.0:
                for k in range(m):
                    buf[i, k] = W_perm[n, start + i, k] - li * buf[i, k]
            else:
                for k in range(m):
                    buf[i, k] = W_perm[n, start + i, k]
        _lu_solve_mat(LU[n], P[n], buf)
        for i in range(s):
            for k in range(m):
                W_perm[n, start + i, k] = buf[i, k]


@njit(**_JIT_OPTS)
def _backsub_block_multi(G, start, s, W_perm, buf):
    N = W_perm.shape[0]
    m = W_perm.shape[2]
    for n in range(N - 2, -1, -1):
        prod = np.dot(G[n], buf)
        for i in range(s):
            for k in range(m):
                val = W_perm[n, start + i, k] - prod[i, k]
                W_perm[n, start + i, k] = val
                buf[i, k] = val


@njit(**_JIT_OPTS)
def _solve_block_multi(LU, G, P, Lo_blk, start, s, W_perm):
    """Batched multi-RHS block-Thomas solve for one multi-species component."""
    buf = np.empty((s, W_perm.shape[2]), dtype=np.float64)
    _forward_block_multi(LU, P, Lo_blk, start, s, W_perm, buf)
    _backsub_block_multi(G, start, s, W_perm, buf)


@njit(**_JIT_OPTS)
def _gather_comp_rhs_multi(B, pinned, perm_y, start, s, W_perm):
    N = B.shape[0]
    m = B.shape[2]
    for n in range(N):
        for i in range(s):
            r = perm_y[start + i]
            is_pin = pinned[r, n]
            for k in range(m):
                W_perm[n, start + i, k] = 0.0 if is_pin else B[n, r, k]


@njit(**_JIT_OPTS)
def _apply_upstream_multi(J_chem, pinned, up_start, up_end, up_row_local, up_col_perm,
                          up_row_orig, up_col_orig, start, W_perm):
    N = W_perm.shape[0]
    m = W_perm.shape[2]
    for u in range(up_start, up_end):
        col_dst = start + up_row_local[u]
        col_src = up_col_perm[u]
        ro = up_row_orig[u]
        co = up_col_orig[u]
        for n in range(N):
            if not pinned[ro, n]:
                jval = J_chem[n, ro, co]
                for k in range(m):
                    W_perm[n, col_dst, k] += jval * W_perm[n, col_src, k]


@njit(**_JIT_OPTS)
def _scatter_multi(perm_y, W_perm, W_out):
    N = W_perm.shape[0]
    S_act = perm_y.shape[0]
    m = W_perm.shape[2]
    W_out[:, :, :] = 0.0
    for n in range(N):
        for p in range(S_act):
            r = perm_y[p]
            for k in range(m):
                val = W_perm[n, p, k]
                if not np.isfinite(val):
                    return False
                W_out[n, r, k] = val
    return True


@njit(**_JIT_OPTS)
def _scc_solve_multi_core(J_chem, pinned, perm_y, comp_starts, comp_sizes, blk_offsets, single_idx,
                          up_comp_starts, up_row_local, up_col_perm, up_row_orig, up_col_orig,
                          LU_buf, G_buf, P_buf, td_d, td_l, td_u, Lo_blk, W_perm, B):
    N = B.shape[0]
    n_comp = comp_sizes.shape[0]
    for c in range(n_comp):
        start = comp_starts[c]
        s = comp_sizes[c]
        _gather_comp_rhs_multi(B, pinned, perm_y, start, s, W_perm)
        _apply_upstream_multi(
            J_chem, pinned, up_comp_starts[c], up_comp_starts[c + 1],
            up_row_local, up_col_perm, up_row_orig, up_col_orig, start, W_perm)
        if s == 1:
            _solve_singleton_multi(td_d, td_l, td_u, single_idx[c], W_perm, start)
        else:
            off = N * blk_offsets[c]
            span = N * s * s
            LU = LU_buf[off:off + span].reshape((N, s, s))
            G = G_buf[off:off + span].reshape((N, s, s))
            P = P_buf[:, start:start + s]
            _solve_block_multi(LU, G, P, Lo_blk, start, s, W_perm)


@njit(**_JIT_OPTS)
def _check_finite_w_perm(W_perm, S_act, m):
    N = W_perm.shape[0]
    for n in range(N):
        for p in range(S_act):
            for k in range(m):
                if not np.isfinite(W_perm[n, p, k]):
                    return False
    return True


@njit(**_JIT_OPTS)
def scc_solve_multi(J_chem, pinned, perm_y, comp_starts, comp_sizes, blk_offsets, single_idx,
                    up_comp_starts, up_row_local, up_col_perm, up_row_orig, up_col_orig,
                    LU_buf, G_buf, P_buf, td_d, td_l, td_u, Lo_blk, W_perm, B, W_out):
    """Solve M W = B for m right-hand sides in one batched pass (Phase B #160 hook)."""
    _scc_solve_multi_core(
        J_chem, pinned, perm_y, comp_starts, comp_sizes, blk_offsets, single_idx,
        up_comp_starts, up_row_local, up_col_perm, up_row_orig, up_col_orig,
        LU_buf, G_buf, P_buf, td_d, td_l, td_u, Lo_blk, W_perm, B)
    return _scatter_multi(perm_y, W_perm, W_out)


@njit(**_JIT_OPTS)
def schur_factor(J_chem, pinned, perm_y, comp_starts, comp_sizes, blk_offsets, single_idx,
                 up_comp_starts, up_row_local, up_col_perm, up_row_orig, up_col_orig,
                 LU_buf, G_buf, P_buf, td_d, td_l, td_u, Lo_blk,
                 W_perm, B, C, Dz, W_out, Sc, scpiv):
    """Factor bordered Schur complement S = Dz - C A^{-1} B (Phase B #160 hook).

    B: (N, S_tot, m), C: (m, N, S_tot), Dz: (m, m).
    """
    if not scc_solve_multi(
        J_chem, pinned, perm_y, comp_starts, comp_sizes, blk_offsets, single_idx,
        up_comp_starts, up_row_local, up_col_perm, up_row_orig, up_col_orig,
        LU_buf, G_buf, P_buf, td_d, td_l, td_u, Lo_blk, W_perm, B, W_out,
    ):
        return False
    m = Dz.shape[0]
    N = B.shape[0]
    S_tot = B.shape[1]
    for r in range(m):
        for k in range(m):
            acc = 0.0
            for n in range(N):
                for s in range(S_tot):
                    acc += C[r, n, s] * W_out[n, s, k]
            Sc[r, k] = Dz[r, k] - acc
    return _lu_inplace(Sc, scpiv)


@njit(**_JIT_OPTS)
def _schur_update_x(W_out, z_out, x_out):
    N = x_out.shape[0]
    S_tot = x_out.shape[1]
    m = z_out.shape[0]
    for n in range(N):
        for s in range(S_tot):
            acc = 0.0
            for k in range(m):
                acc += W_out[n, s, k] * z_out[k]
            val = x_out[n, s] - acc
            if not np.isfinite(val):
                return False
            x_out[n, s] = val
    return True


@njit(**_JIT_OPTS)
def schur_solve(J_chem, pinned, perm_y, comp_starts, comp_sizes, blk_offsets, single_idx,
                up_comp_starts, up_row_local, up_col_perm, up_row_orig, up_col_orig,
                LU_buf, G_buf, P_buf, td_d, td_l, td_u, Lo_blk, x_perm,
                C, W_out, Sc, scpiv, rhs, rhs_z, x_out, z_out):
    """Solve bordered system [[A, B], [C, Dz]] [x, z] = [rhs, rhs_z]."""
    if not scc_solve(
        J_chem, pinned, perm_y, comp_starts, comp_sizes, blk_offsets, single_idx,
        up_comp_starts, up_row_local, up_col_perm, up_row_orig, up_col_orig,
        LU_buf, G_buf, P_buf, td_d, td_l, td_u, Lo_blk, x_perm, rhs, x_out,
    ):
        return False
    m = Sc.shape[0]
    N = rhs.shape[0]
    S_tot = rhs.shape[1]
    for r in range(m):
        acc = 0.0
        for n in range(N):
            for s in range(S_tot):
                acc += C[r, n, s] * x_out[n, s]
        z_out[r] = rhs_z[r] - acc
    _lu_solve_vec(Sc, scpiv, z_out)
    for r in range(m):
        if not np.isfinite(z_out[r]):
            return False
    return _schur_update_x(W_out, z_out, x_out)


@njit(**_JIT_OPTS)
def _find_perm_idx(perm_y, target):
    for p in range(perm_y.shape[0]):
        if perm_y[p] == target:
            return p
    return -1


@njit(**_JIT_OPTS)
def _sparse_c_dot_x_perm(perm_y, res_idx, C_node0, C_diag, x_perm, rhs_z, z_out):
    m = res_idx.shape[0]
    N = x_perm.shape[0]
    S_act = perm_y.shape[0]
    for r in range(m):
        acc = 0.0
        for p in range(S_act):
            c0 = C_node0[r, perm_y[p]]
            if c0 != 0.0:
                acc += c0 * x_perm[0, p]
        p_r = _find_perm_idx(perm_y, res_idx[r])
        if p_r >= 0:
            for n in range(1, N):
                cd = C_diag[r, n]
                if cd != 0.0:
                    acc += cd * x_perm[n, p_r]
        z_out[r] = rhs_z[r] - acc


@njit(**_JIT_OPTS)
def _contract_sparse_c_w_perm(perm_y, res_idx, C_node0, C_diag, Dz, W_perm, Sc):
    m = res_idx.shape[0]
    N = W_perm.shape[0]
    S_act = perm_y.shape[0]
    for r in range(m):
        for k in range(m):
            Sc[r, k] = Dz[r, k]
        for p in range(S_act):
            c0 = C_node0[r, perm_y[p]]
            if c0 != 0.0:
                for k in range(m):
                    Sc[r, k] -= c0 * W_perm[0, p, k]
        p_r = _find_perm_idx(perm_y, res_idx[r])
        if p_r >= 0:
            for n in range(1, N):
                cd = C_diag[r, n]
                if cd != 0.0:
                    for k in range(m):
                        Sc[r, k] -= cd * W_perm[n, p_r, k]


@njit(**_JIT_OPTS)
def _schur_update_x_perm(perm_y, pinned, W_perm, x_perm, z_out, x_out):
    N = x_out.shape[0]
    S_act = perm_y.shape[0]
    m = z_out.shape[0]
    x_out[:, :] = 0.0
    for n in range(N):
        for p in range(S_act):
            s = perm_y[p]
            if pinned[s, n]:
                continue
            acc = 0.0
            for k in range(m):
                acc += W_perm[n, p, k] * z_out[k]
            val = x_perm[n, p] - acc
            if not np.isfinite(val):
                return False
            x_out[n, s] = val
    return True


@njit(**_JIT_OPTS)
def schur_factor_sparse_c(
    J_chem, pinned, perm_y, comp_starts, comp_sizes, blk_offsets, single_idx,
    up_comp_starts, up_row_local, up_col_perm, up_row_orig, up_col_orig,
    LU_buf, G_buf, P_buf, td_d, td_l, td_u, Lo_blk,
    W_perm, B, res_idx, C_node0, C_diag, Dz, Sc, scpiv,
):
    """Factor bordered Schur complement Sc = Dz - C A^{-1} B directly in W_perm order."""
    _scc_solve_multi_core(
        J_chem, pinned, perm_y, comp_starts, comp_sizes, blk_offsets, single_idx,
        up_comp_starts, up_row_local, up_col_perm, up_row_orig, up_col_orig,
        LU_buf, G_buf, P_buf, td_d, td_l, td_u, Lo_blk, W_perm, B)
    m = res_idx.shape[0]
    if not _check_finite_w_perm(W_perm, perm_y.shape[0], m):
        return False
    _contract_sparse_c_w_perm(perm_y, res_idx, C_node0, C_diag, Dz, W_perm, Sc)
    return _lu_inplace(Sc, scpiv)


@njit(**_JIT_OPTS)
def schur_solve_sparse_c(
    J_chem, pinned, perm_y, comp_starts, comp_sizes, blk_offsets, single_idx,
    up_comp_starts, up_row_local, up_col_perm, up_row_orig, up_col_orig,
    LU_buf, G_buf, P_buf, td_d, td_l, td_u, Lo_blk, x_perm,
    res_idx, C_node0, C_diag, W_perm, Sc, scpiv, rhs, rhs_z, x_out, z_out,
):
    """Solve bordered system using structured sparse C in W_perm order; writes z into x_out[0, res_idx]."""
    _scc_solve_core(
        J_chem, pinned, perm_y, comp_starts, comp_sizes, blk_offsets, single_idx,
        up_comp_starts, up_row_local, up_col_perm, up_row_orig, up_col_orig,
        LU_buf, G_buf, P_buf, td_d, td_l, td_u, Lo_blk, x_perm, rhs)
    _sparse_c_dot_x_perm(perm_y, res_idx, C_node0, C_diag, x_perm, rhs_z, z_out)
    _lu_solve_vec(Sc, scpiv, z_out)
    m = res_idx.shape[0]
    for r in range(m):
        if not np.isfinite(z_out[r]):
            return False
    if not _schur_update_x_perm(perm_y, pinned, W_perm, x_perm, z_out, x_out):
        return False
    for r in range(m):
        x_out[0, res_idx[r]] = z_out[r]
    return True


@njit(**_JIT_OPTS)
def res_init_static(sub_t, pinned, res_idx, res_alpha, res_den, R_face, res_Wirr, B_res, C_diag):
    """Populate transport-only entries of B_res and C_diag once per step."""
    B_res[:, :, :] = 0.0
    C_diag[:, :] = 0.0
    N = B_res.shape[0]
    m = res_idx.shape[0]
    for k in range(m):
        s = res_idx[k]
        inv_den = 1.0 / res_den[k]
        if N > 1 and not pinned[s, 1]:
            B_res[1, s, k] = -sub_t[s, 0]
            C_diag[k, 1] = R_face[s, 0] * inv_den
        for n in range(1, N):
            if not pinned[s, n]:
                B_res[n, s, k] -= res_alpha[k, n]
                C_diag[k, n] -= res_Wirr[k, n] * inv_den


@njit(**_JIT_OPTS)
def res_refresh_jac(J_chem, pinned, res_idx, res_eps, B_res, C_node0):
    """Update node-0 chemistry coupling in B_res[0] and C_node0 on Jacobian refresh."""
    m = res_idx.shape[0]
    S_tot = J_chem.shape[1]
    for k in range(m):
        s = res_idx[k]
        ek = res_eps[k]
        for j in range(S_tot):
            if pinned[j, 0]:
                B_res[0, j, k] = 0.0
                C_node0[k, j] = 0.0
            else:
                B_res[0, j, k] = -J_chem[0, j, s]
                C_node0[k, j] = -ek * J_chem[0, s, j]


@njit(**_JIT_OPTS)
def res_fill_Dz(J_chem, res_idx, res_eps, res_den, L_face, res_Wsum, inv_hg, Dz_res):
    """Fill the m x m bordered reservoir diagonal block Dz for the current attempt step."""
    m = res_idx.shape[0]
    for k in range(m):
        sk = res_idx[k]
        ek = res_eps[k]
        diag_extra = inv_hg + (L_face[sk, 0] + res_Wsum[k]) / res_den[k]
        for col in range(m):
            sl = res_idx[col]
            val = -ek * J_chem[0, sk, sl]
            if k == col:
                val += diag_extra
            Dz_res[k, col] = val


@njit(**_JIT_OPTS)
def res_add_rhs(Y, Fc, pinned, res_idx, res_S, res_m0, res_den, res_alpha, res_Wirr, L_face, R_face, F_out):
    """Add reservoir irrigation forcing to interior nodes and evaluate reservoir dz/dt at node 0."""
    N = Y.shape[0]
    m = res_idx.shape[0]
    for k in range(m):
        s = res_idx[k]
        z = Y[0, s]
        irr_sum = 0.0
        for n in range(1, N):
            if not pinned[s, n]:
                F_out[n, s] += res_alpha[k, n] * z
            ew = res_Wirr[k, n]
            if ew != 0.0:
                irr_sum += ew * (Y[n, s] - z)
        L0 = L_face[s, 0]
        R0 = R_face[s, 0]
        c1 = Y[1, s]
        j_half = L0 * (z - c1) + (L0 + R0) * c1
        F_out[0, s] = (-j_half + res_m0[k] * Fc[0, s] + irr_sum + res_S[k]) / res_den[k]


@njit(**_JIT_OPTS)
def violates_reservoir_floor(Ynew, res_idx, res_floor):
    """Return (species_idx, 0) of first reservoir entry below its floor, or (-1, -1)."""
    m = res_idx.shape[0]
    for k in range(m):
        fl = res_floor[k]
        if np.isfinite(fl):
            s = res_idx[k]
            if Ynew[0, s] < fl:
                return s, 0
    return -1, -1


@njit(**_JIT_OPTS)
def res_book(h, Y, Y2, Y3, w_vec, L_face, R_face, res_idx, res_m0,
             K0, K2, K3, b12, b3, b4, m1, m3, m4, top_flux, dz_accum):
    """Book exact stage face flux and half-cell increment -m0 * dz into top_flux, accumulating dz."""
    m = res_idx.shape[0]
    for k in range(m):
        s = res_idx[k]
        L0 = L_face[s, 0]
        R0 = R_face[s, 0]
        sLR = L0 + R0
        j0 = L0 * (Y[0, s] - Y[1, s]) + sLR * Y[1, s]
        j2 = L0 * (Y2[0, s] - Y2[1, s]) + sLR * Y2[1, s]
        j3 = L0 * (Y3[0, s] - Y3[1, s]) + sLR * Y3[1, s]
        j_half = b12 * j0 + b3 * j2 + b4 * j3 + L0 * w_vec[0, s] + R0 * w_vec[1, s]
        dz = m1 * K0[0, s] + m3 * K2[0, s] + m4 * K3[0, s]
        top_flux[s] += -h * j_half - res_m0[k] * dz
        dz_accum[k] += dz


@njit(**_JIT_OPTS)
def add_transport_rhs(Y, Fc, diag_t, sub_t, sup_t, rhs_const, pinned, F_out):
    """Combine F_chem + F_transport and zero pinned entries; shapes are (N, S_tot)."""
    N = Y.shape[0]
    S_tot = Y.shape[1]
    for n in range(N):
        for s in range(S_tot):
            if pinned[s, n]:
                F_out[n, s] = 0.0
            else:
                val = Fc[n, s] + diag_t[s, n] * Y[n, s] + rhs_const[s, n]
                if n > 0:
                    val += sub_t[s, n - 1] * Y[n - 1, s]
                if n < N - 1:
                    val += sup_t[s, n] * Y[n + 1, s]
                F_out[n, s] = val


@njit(**_JIT_OPTS)
def initial_step_norm(Y, F0, pinned, rtol, atol):
    """Weighted max norm of F(Y0) over non-pinned active entries for h0 selection."""
    N = Y.shape[0]
    S_tot = Y.shape[1]
    d1 = 0.0
    for n in range(N):
        for s in range(S_tot):
            if pinned[s, n]:
                continue
            val = F0[n, s]
            if not np.isfinite(val):
                return np.inf
            ratio = abs(val) / (atol[s] + rtol * abs(Y[n, s]))
            if ratio > d1:
                d1 = ratio
    return d1


@njit(**_JIT_OPTS)
def weighted_max_norm_and_update(Y, K0, K2, K3, pinned, rtol, atol, m1, m3, m4, Ynew):
    """Compute textbook Rodas3 update Ynew and weighted max error norm of K3."""
    N = Y.shape[0]
    S_tot = Y.shape[1]
    err = 0.0
    for n in range(N):
        for s in range(S_tot):
            if pinned[s, n]:
                Ynew[n, s] = Y[n, s]
                continue
            yn = Y[n, s] + m1 * K0[n, s] + m3 * K2[n, s] + m4 * K3[n, s]
            Ynew[n, s] = yn
            ek = K3[n, s]
            if not np.isfinite(yn) or not np.isfinite(ek):
                return np.inf
            scale = atol[s] + rtol * max(abs(yn), abs(Y[n, s]))
            ratio = abs(ek) / scale
            if ratio > err:
                err = ratio
    return err


@njit(**_JIT_OPTS)
def violates_floor(Ynew, pinned, floor):
    """Return (species_idx, node_idx) of first entry below floor, or (-1, -1)."""
    N = Ynew.shape[0]
    S_tot = Ynew.shape[1]
    for s in range(S_tot):
        fl = floor[s]
        if not np.isfinite(fl):
            continue
        for n in range(N):
            if not pinned[s, n] and Ynew[n, s] < fl:
                return s, n
    return -1, -1


@njit(inline='always', **_JIT_OPTS)
def _book_end_dirichlet(h, n, N, s, bc_top_kind, bc_bot_kind, L_face, R_face,
                        masses, Cbar, fc_bar, top_flux, bot_flux):
    if n == 0:
        tk = bc_top_kind[s]
        if tk == 0:
            j_half = L_face[s, 0] * Cbar[0, s] + R_face[s, 0] * Cbar[1, s]
            top_flux[s] += h * (-j_half + masses[s, 0] * fc_bar)
        elif tk == 3:
            top_flux[s] += h * masses[s, 0] * fc_bar
    if n == N - 1 and bc_bot_kind[s] == 0:
        j_end = L_face[s, N - 2] * Cbar[N - 2, s] + R_face[s, N - 2] * Cbar[N - 1, s]
        bot_flux[s] += h * (j_end + masses[s, N - 1] * fc_bar)


@njit(**_JIT_OPTS)
def _book_reaction_and_dirichlet(h, Fc0, Fc2, Fc3, J_chem, masses, is_transported,
                                 bc_top_kind, bc_bot_kind, L_face, R_face, w_vec, Cbar,
                                 b12, b3, b4, top_flux, bot_flux, rxn_amounts):
    N = Cbar.shape[0]
    S_tot = Cbar.shape[1]
    for n in range(N):
        is_end = n == 0 or n == N - 1
        for s in range(S_tot):
            jw = 0.0
            for j in range(S_tot):
                jw += J_chem[n, s, j] * w_vec[n, j]
            fc_bar = b12 * Fc0[n, s] + b3 * Fc2[n, s] + b4 * Fc3[n, s] + jw
            rxn_amounts[s] += h * masses[s, n] * fc_bar
            if is_end and is_transported[s]:
                _book_end_dirichlet(
                    h, n, N, s, bc_top_kind, bc_bot_kind, L_face, R_face,
                    masses, Cbar, fc_bar, top_flux, bot_flux)


@njit(inline='always', **_JIT_OPTS)
def _book_species_nonlocal(h, s, tk, Cbar, exch_weight, exch_c0, nonlocal_out):
    N = Cbar.shape[0]
    c0 = Cbar[0, s] if tk == 3 else exch_c0[s]
    nl = 0.0
    for n in range(N):
        ew = exch_weight[s, n]
        if ew != 0.0:
            nl += ew * (Cbar[n, s] - c0)
    nonlocal_out[s] += h * nl


@njit(**_JIT_OPTS)
def _book_nonlocal_and_fluxes(h, Cbar, is_transported, bc_top_kind, bc_bot_kind,
                              bc_top_val, bc_bot_val, q_top, q_bot, exch_weight, exch_c0,
                              top_flux, top_adv, bot_flux, bot_adv, nonlocal_out):
    N = Cbar.shape[0]
    S_tot = Cbar.shape[1]
    for s in range(S_tot):
        if not is_transported[s]:
            continue
        top_adv[s] += -h * q_top[s] * Cbar[0, s]
        bot_adv[s] += h * q_bot[s] * Cbar[N - 1, s]
        tk = bc_top_kind[s]
        if tk == 1:
            top_flux[s] += -h * (bc_top_val[s] + q_top[s] * Cbar[0, s])
        elif tk == 2:
            top_flux[s] += -h * bc_top_val[s]
        bk = bc_bot_kind[s]
        if bk == 1:
            bot_flux[s] += h * (-bc_bot_val[s] + q_bot[s] * Cbar[N - 1, s])
        elif bk == 2:
            bot_flux[s] += -h * bc_bot_val[s]
        _book_species_nonlocal(h, s, tk, Cbar, exch_weight, exch_c0, nonlocal_out)


@njit(**_JIT_OPTS)
def _book_rate_amounts(h, volumes, rate_theta, R0, R2, R3, dRw, b12, b3, b4, rate_amounts):
    n_rates = rate_amounts.shape[0]
    N = volumes.shape[0]
    for r in range(n_rates):
        acc = 0.0
        for n in range(N):
            r_bar = b12 * R0[n, r] + b3 * R2[n, r] + b4 * R3[n, r] + dRw[n, r]
            acc += volumes[n] * rate_theta[r, n] * r_bar
        rate_amounts[r] += h * acc


@njit(**_JIT_OPTS)
def book_accepted_step(h, Y, K0, K1, K2, K3, Fc0, Fc2, Fc3, J_chem,
                       masses, volumes, rate_theta, R0, R2, R3, dRw,
                       is_transported, bc_top_kind, bc_bot_kind, bc_top_val, bc_bot_val,
                       L_face, R_face, q_top, q_bot, exch_weight, exch_c0,
                       w_vec, Cbar, cbar_k0, cbar_k2, b12, b3, b4,
                       top_flux, top_adv, bot_flux, bot_adv, nonlocal_out,
                       rxn_amounts, rate_amounts):
    """Book exact discrete conservation functionals for one accepted Rodas3 step.

    Caller populates w_vec = sum b_i K_i before invoking this function.
    """
    N = Y.shape[0]
    S_tot = Y.shape[1]
    for n in range(N):
        for s in range(S_tot):
            Cbar[n, s] = Y[n, s] + cbar_k0 * K0[n, s] + cbar_k2 * K2[n, s] + w_vec[n, s]
    _book_reaction_and_dirichlet(
        h, Fc0, Fc2, Fc3, J_chem, masses, is_transported,
        bc_top_kind, bc_bot_kind, L_face, R_face, w_vec, Cbar,
        b12, b3, b4, top_flux, bot_flux, rxn_amounts)
    _book_nonlocal_and_fluxes(
        h, Cbar, is_transported, bc_top_kind, bc_bot_kind,
        bc_top_val, bc_bot_val, q_top, q_bot, exch_weight, exch_c0,
        top_flux, top_adv, bot_flux, bot_adv, nonlocal_out)
    if rate_amounts.shape[0] > 0:
        _book_rate_amounts(h, volumes, rate_theta, R0, R2, R3, dRw, b12, b3, b4, rate_amounts)


# Template for the per-model compiled monolithic driver module.
# Combined with lowering.source (_rhs, _rhs_jac, _rates, _rates_jvp) in reaction_backend.
MONOLITHIC_DRIVER_SOURCE = r"""
from porousmedialab._ros3_power import _npow
from porousmedialab._monolithic_numba import (
    _GAMMA, _C21, _C31, _C32, _C41, _C42, _C43, _A31, _A41, _A43,
    _M1, _M3, _M4, _B1, _B2, _B3, _B4, _B12, _CBAR_K0, _CBAR_K2,
    scc_factor, scc_solve, schur_factor_sparse_c, schur_solve_sparse_c,
    res_init_static, res_refresh_jac, res_fill_Dz, res_add_rhs, res_book,
    violates_reservoir_floor, add_transport_rhs, initial_step_norm,
    weighted_max_norm_and_update, violates_floor, book_accepted_step,
)

_EPS = 2.220446049250313e-16


@jit
def _clip(value, lower, upper):
    if value < lower:
        return lower
    if value > upper:
        return upper
    return value


@jit
def _flag(value):
    return 1.0 if value else 0.0


@jit
def _where(condition, yes, no):
    return yes if condition != 0.0 else no


@jit
def _guard(value, selected):
    return value if selected else np.nan


@jit
def _sign(value):
    if value > 0.0:
        return 1.0
    if value < 0.0:
        return -1.0
    return 0.0 if value == 0.0 else value


@jit
def _power(base, exponent, scalar):
    if scalar:
        if exponent == -1.0:
            return 1.0 / base
        if exponent == 0.0:
            return 1.0
        if exponent == 0.5:
            return np.sqrt(base)
        if exponent == 1.0:
            return base
        if exponent == 2.0:
            return base * base
    return _npow(base, exponent)


@jit
def _node_rhs_finite(Fc_n, ph_row):
    S = Fc_n.shape[0]
    for s in range(S):
        if s != ph_row and not np.isfinite(Fc_n[s]):
            return False
    return True


@jit
def _eval_all_rhs_rates(Y, P, PG, Fc, R_out, ph_row):
    N = Y.shape[0]
    ph_fail = False
    ok = True
    for n in range(N):
        _rhs_rates(Y[n], P[n], PG[n], Fc[n], R_out[n])
        if ph_row >= 0 and np.isnan(Fc[n, ph_row]):
            ph_fail = True
            ok = False
        elif not _node_rhs_finite(Fc[n], ph_row):
            ok = False
    return ok, ph_fail


@jit
def _node_jac_finite(Fc_n, J_n, ph_row):
    S = Fc_n.shape[0]
    for s in range(S):
        if s == ph_row:
            continue
        if not np.isfinite(Fc_n[s]):
            return False
        for j in range(S):
            if j != ph_row and not np.isfinite(J_n[s, j]):
                return False
    return True


@jit
def _node_slopes(n, Y, P, PG, Fc, J_chem, ftmp):
    _rhs_jac(Y[n], P[n], PG[n], Fc[n], J_chem[n])


@jit
def _tangent_slopes(n, Y, P, PG, ph_row, J_chem, ftmp):
    _rhs_jac(Y[n], P[n], PG[n], ftmp, J_chem[n])
    return (ph_row < 0 or np.isfinite(ftmp[ph_row])) and _node_jac_finite(ftmp, J_chem[n], ph_row)


@jit
def _eval_all_jac(Y, P, PG, Fc, J_chem, ph_row, known, ftmp):
    N = Y.shape[0]
    ph_fail = False
    ok = True
    for n in range(N):
        if known[n] > 0:
            continue
        _node_slopes(n, Y, P, PG, Fc, J_chem, ftmp)
        if ph_row >= 0 and np.isnan(Fc[n, ph_row]):
            ph_fail = True
            ok = False
        elif not _node_jac_finite(Fc[n], J_chem[n], ph_row):
            ok = False
    return ok, ph_fail


@jit
def _node_rates_jvp(n, Y, w_vec, P, PG, R0, dRw, Y_tan, tan_flag, rtmp):
    if len(rtmp) > 0:
        _rates_jvp(Y[n], w_vec[n], P[n], PG[n], R0[n], dRw[n])
        if tan_flag[n]:
            # Match the species Jacobian's tangent state while keeping R0 at Y.
            _rates_jvp(Y_tan[n], w_vec[n], P[n], PG[n], rtmp, dRw[n])


@jit
def _without_traces(Y, band, Y_read):
    # Deficits below 1e-3 atol are round-off, but they would switch a sink off. The rates read them as zero.
    for n in range(Y.shape[0]):
        for s in range(Y.shape[1]):
            v = Y[n, s]
            Y_read[n, s] = 0.0 if v < 0.0 and v >= 1e-3 * band[s] else v


@jit
def _hold(n, Y, F0, band, Y_tan):
    # Guarded entries in [-atol, -1e-3 atol) that move up (F0 > 0) read the 0+ side of the kink.
    flag = False
    for s in range(Y.shape[1]):
        v = Y[n, s]
        if v >= band[s] and v < 1e-3 * band[s] and F0[n, s] > 0.0:
            Y_tan[n, s] = 0.0
            flag = True
        else:
            Y_tan[n, s] = v
    return flag


@jit
def _project_tangent(Y, P, PG, ph_row, F0, band, J_chem, Y_tan, tan_flag, known, ftmp):
    for n in range(Y.shape[0]):
        tan_flag[n] = _hold(n, Y, F0, band, Y_tan)
        if tan_flag[n] and known[n] < 2 and not _tangent_slopes(n, Y_tan, P, PG, ph_row, J_chem, ftmp):
            return 3
    return 0


@jit
def _stage_state1(Y, pinned, K0, a1, out):
    N = Y.shape[0]
    S = Y.shape[1]
    for n in range(N):
        for s in range(S):
            out[n, s] = Y[n, s] if pinned[s, n] else Y[n, s] + a1 * K0[n, s]


@jit
def _stage_state2(Y, pinned, K0, K2, a1, a3, out):
    N = Y.shape[0]
    S = Y.shape[1]
    for n in range(N):
        for s in range(S):
            out[n, s] = Y[n, s] if pinned[s, n] else Y[n, s] + a1 * K0[n, s] + a3 * K2[n, s]


@jit
def _combine_rhs1(F0, K0, c1, out):
    N = F0.shape[0]
    S = F0.shape[1]
    for n in range(N):
        for s in range(S):
            out[n, s] = F0[n, s] + c1 * K0[n, s]


@jit
def _combine_rhs2(F2, K0, K1, c1, c2, out):
    N = F2.shape[0]
    S = F2.shape[1]
    for n in range(N):
        for s in range(S):
            out[n, s] = F2[n, s] + c1 * K0[n, s] + c2 * K1[n, s]


@jit
def _combine_rhs3(F3, K0, K1, K2, c1, c2, c3, out):
    N = F3.shape[0]
    S = F3.shape[1]
    for n in range(N):
        for s in range(S):
            out[n, s] = F3[n, s] + c1 * K0[n, s] + c2 * K1[n, s] + c3 * K2[n, s]


@jit
def _lin_solve(J_chem, pinned, perm_y, comp_starts, comp_sizes, blk_offsets, single_idx,
               up_comp_starts, up_row_local, up_col_perm, up_row_orig, up_col_orig,
               LU_buf, G_buf, P_buf, td_d, td_l, td_u, Lo_blk, x_perm,
               res_idx, C_node0, C_diag, W_perm, Sc_res, scpiv_res, rhs_z, z_out,
               rhs, x_out):
    m = res_idx.shape[0]
    if m == 0:
        return scc_solve(
            J_chem, pinned, perm_y, comp_starts, comp_sizes, blk_offsets, single_idx,
            up_comp_starts, up_row_local, up_col_perm, up_row_orig, up_col_orig,
            LU_buf, G_buf, P_buf, td_d, td_l, td_u, Lo_blk, x_perm, rhs, x_out)
    for k in range(m):
        rhs_z[k] = rhs[0, res_idx[k]]
    return schur_solve_sparse_c(
        J_chem, pinned, perm_y, comp_starts, comp_sizes, blk_offsets, single_idx,
        up_comp_starts, up_row_local, up_col_perm, up_row_orig, up_col_orig,
        LU_buf, G_buf, P_buf, td_d, td_l, td_u, Lo_blk, x_perm,
        res_idx, C_node0, C_diag, W_perm, Sc_res, scpiv_res, rhs, rhs_z, x_out, z_out)


@jit
def _eval_stage_rhs(Y_s, P, PG, ph_row, Fc_s, R_s, diag_t, sub_t, sup_t, rhs_const, pinned,
                    L_face, R_face, res_idx, res_S, res_m0, res_den, res_alpha, res_Wirr,
                    F_s, counters):
    counters[4] += 1
    ok, ph_fail = _eval_all_rhs_rates(Y_s, P, PG, Fc_s, R_s, ph_row)
    if not ok:
        if ph_fail:
            counters[8] += 1
            return 2
        return 1
    add_transport_rhs(Y_s, Fc_s, diag_t, sub_t, sup_t, rhs_const, pinned, F_s)
    if res_idx.shape[0] > 0:
        res_add_rhs(Y_s, Fc_s, pinned, res_idx, res_S, res_m0, res_den,
                    res_alpha, res_Wirr, L_face, R_face, F_s)
    return 0


@jit
def _rodas3_stages(h, Y, P, PG, ph_row, F0, Fc2, Fc3, F2, F3, Y2, Y3, R2, R3,
                   diag_t, sub_t, sup_t, rhs_const, pinned, pinned_eff, L_face, R_face,
                   res_idx, res_S, res_m0, res_den, res_alpha, res_Wirr,
                   C_node0, C_diag, W_perm, Sc_res, scpiv_res, rhs_z, z_out,
                   J_chem, perm_y, comp_starts, comp_sizes, blk_offsets, single_idx,
                   up_comp_starts, up_row_local, up_col_perm, up_row_orig, up_col_orig,
                   LU_buf, G_buf, P_buf, td_d, td_l, td_u, Lo_blk, x_perm,
                   rhs_tmp, K0, K1, K2, K3, counters):
    inv_h = 1.0 / h
    counters[7] += 1
    if not _lin_solve(
        J_chem, pinned, perm_y, comp_starts, comp_sizes, blk_offsets, single_idx,
        up_comp_starts, up_row_local, up_col_perm, up_row_orig, up_col_orig,
        LU_buf, G_buf, P_buf, td_d, td_l, td_u, Lo_blk, x_perm,
        res_idx, C_node0, C_diag, W_perm, Sc_res, scpiv_res, rhs_z, z_out, F0, K0,
    ):
        return 1
    _combine_rhs1(F0, K0, _C21 * inv_h, rhs_tmp)
    counters[7] += 1
    if not _lin_solve(
        J_chem, pinned, perm_y, comp_starts, comp_sizes, blk_offsets, single_idx,
        up_comp_starts, up_row_local, up_col_perm, up_row_orig, up_col_orig,
        LU_buf, G_buf, P_buf, td_d, td_l, td_u, Lo_blk, x_perm,
        res_idx, C_node0, C_diag, W_perm, Sc_res, scpiv_res, rhs_z, z_out, rhs_tmp, K1,
    ):
        return 1
    _stage_state1(Y, pinned_eff, K0, _A31, Y2)
    rc = _eval_stage_rhs(
        Y2, P, PG, ph_row, Fc2, R2, diag_t, sub_t, sup_t, rhs_const, pinned,
        L_face, R_face, res_idx, res_S, res_m0, res_den, res_alpha, res_Wirr, F2, counters)
    if rc != 0:
        return rc
    _combine_rhs2(F2, K0, K1, _C31 * inv_h, _C32 * inv_h, rhs_tmp)
    counters[7] += 1
    if not _lin_solve(
        J_chem, pinned, perm_y, comp_starts, comp_sizes, blk_offsets, single_idx,
        up_comp_starts, up_row_local, up_col_perm, up_row_orig, up_col_orig,
        LU_buf, G_buf, P_buf, td_d, td_l, td_u, Lo_blk, x_perm,
        res_idx, C_node0, C_diag, W_perm, Sc_res, scpiv_res, rhs_z, z_out, rhs_tmp, K2,
    ):
        return 1
    _stage_state2(Y, pinned_eff, K0, K2, _A41, _A43, Y3)
    rc = _eval_stage_rhs(
        Y3, P, PG, ph_row, Fc3, R3, diag_t, sub_t, sup_t, rhs_const, pinned,
        L_face, R_face, res_idx, res_S, res_m0, res_den, res_alpha, res_Wirr, F3, counters)
    if rc != 0:
        return rc
    _combine_rhs3(F3, K0, K1, K2, _C41 * inv_h, _C42 * inv_h, _C43 * inv_h, rhs_tmp)
    counters[7] += 1
    if not _lin_solve(
        J_chem, pinned, perm_y, comp_starts, comp_sizes, blk_offsets, single_idx,
        up_comp_starts, up_row_local, up_col_perm, up_row_orig, up_col_orig,
        LU_buf, G_buf, P_buf, td_d, td_l, td_u, Lo_blk, x_perm,
        res_idx, C_node0, C_diag, W_perm, Sc_res, scpiv_res, rhs_z, z_out, rhs_tmp, K3,
    ):
        return 1
    return 0


@jit
def _set_failure(counters, step_info, code, t_val, h_val, vs, vn):
    counters[9] = code
    counters[10] = vs
    counters[11] = vn
    step_info[2] = t_val
    step_info[3] = h_val


@jit
def _eval_jac_and_rhs(Y, P, PG, ph_row, diag_t, sub_t, sup_t, rhs_const, pinned, L_face, R_face,
                      res_idx, res_S, res_m0, res_den, res_eps, res_alpha, res_Wirr,
                      B_res, C_node0, Fc0, J_chem, F0, counters, band, Y_read, Y_tan, tan_flag, known, ftmp):
    # Nodes with known = 1 have their rates and slopes already, those with known = 2 also the slopes of the tangent.
    counters[4] += 1
    counters[5] += 1
    _without_traces(Y, band, Y_read)
    ok, ph_fail = _eval_all_jac(Y_read, P, PG, Fc0, J_chem, ph_row, known, ftmp)
    if not ok:
        if ph_fail:
            counters[8] += 1
            return 5
        return 3
    add_transport_rhs(Y, Fc0, diag_t, sub_t, sup_t, rhs_const, pinned, F0)
    if res_idx.shape[0] > 0:
        res_add_rhs(Y, Fc0, pinned, res_idx, res_S, res_m0, res_den,
                    res_alpha, res_Wirr, L_face, R_face, F0)
    rc = _project_tangent(Y_read, P, PG, ph_row, F0, band, J_chem, Y_tan, tan_flag, known, ftmp)
    if rc != 0:
        return rc
    if res_idx.shape[0] > 0:
        res_refresh_jac(J_chem, pinned, res_idx, res_eps, B_res, C_node0)
    return 0


@jit
def _initial_step_size(Y, F0, pinned, dt, max_step, rtol, atol):
    d1 = initial_step_norm(Y, F0, pinned, rtol, atol)
    if not np.isfinite(d1):
        return 0.0, False
    h_cap = dt if max_step > dt else max_step
    if d1 == 0.0:
        return h_cap, True
    h = max(1e-8 * dt, 0.1 / d1)
    if h > h_cap:
        h = h_cap
    return h, True


@jit
def _next_step(remaining, h, max_step):
    snap_ms = max_step * (1.0 + 1e-12)
    if remaining <= 1.01 * h and remaining <= snap_ms:
        return remaining, True
    if h >= max_step and remaining > max_step and remaining < 1.5 * max_step:
        return 0.5 * remaining, False
    step = h if h < max_step else max_step
    if remaining <= step:
        return remaining, True
    return step, False


@jit
def _check_limits(step, is_final, t0, t, dt, attempts, max_attempts):
    if attempts >= max_attempts:
        return 1
    if step <= 0.0:
        return 2
    if not is_final and step < 16.0 * _EPS * max(abs(t0 + t), dt):
        return 2
    return 0


@jit
def _step_factor_accept(err, prev_rejected):
    fac = 0.9 * (max(err, 1e-16) ** (-1.0 / 3.0))
    if fac < 0.2:
        fac = 0.2
    elif fac > 5.0:
        fac = 5.0
    if prev_rejected and fac > 1.0:
        fac = 1.0
    return fac


@jit
def _step_factor_reject(err):
    fac = 0.9 * (max(err, 1e-16) ** (-1.0 / 3.0))
    if fac < 0.2:
        fac = 0.2
    elif fac > 0.85:
        fac = 0.85
    return fac


@jit
def _compute_w_vec(K0, K1, K2, K3, w_vec):
    N = K0.shape[0]
    S = K0.shape[1]
    for n in range(N):
        for s in range(S):
            w_vec[n, s] = _B1 * K0[n, s] + _B2 * K1[n, s] + _B3 * K2[n, s] + _B4 * K3[n, s]


@jit
def _accept_step(step, Y, Y2, Y3, Ynew, K0, K1, K2, K3, Fc0, Fc2, Fc3, J_chem, P, PG,
                 masses, volumes, rate_theta, R0, R2, R3, dRw,
                 is_transported, bc_top_kind, bc_bot_kind, bc_top_val, bc_bot_val,
                 L_face, R_face, q_top, q_bot, exch_weight, exch_c0,
                 res_idx, res_m0, dz_accum,
                 w_vec, Cbar, top_flux, top_adv, bot_flux, bot_adv, nonlocal_out,
                 rxn_amounts, rate_amounts, counters, step_info, Y_read, Y_tan, tan_flag, rtmp):
    _compute_w_vec(K0, K1, K2, K3, w_vec)
    for n in range(Y.shape[0]):
        _node_rates_jvp(n, Y_read, w_vec, P, PG, R0, dRw, Y_tan, tan_flag, rtmp)
    book_accepted_step(
        step, Y, K0, K1, K2, K3, Fc0, Fc2, Fc3, J_chem,
        masses, volumes, rate_theta, R0, R2, R3, dRw,
        is_transported, bc_top_kind, bc_bot_kind, bc_top_val, bc_bot_val,
        L_face, R_face, q_top, q_bot, exch_weight, exch_c0,
        w_vec, Cbar, _CBAR_K0, _CBAR_K2, _B12, _B3, _B4,
        top_flux, top_adv, bot_flux, bot_adv, nonlocal_out,
        rxn_amounts, rate_amounts,
    )
    if res_idx.shape[0] > 0:
        res_book(
            step, Y, Y2, Y3, w_vec, L_face, R_face, res_idx, res_m0,
            K0, K2, K3, _B12, _B3, _B4, _M1, _M3, _M4, top_flux, dz_accum)
    counters[0] += 1
    if step < step_info[0]:
        step_info[0] = step
    if step > step_info[1]:
        step_info[1] = step
    Y[:, :] = Ynew


@jit
def _attempt_step(step, Y, P, PG, ph_row, F0, Fc2, Fc3, F2, F3, Y2, Y3, Ynew, R2, R3,
                  diag_t, sub_t, sup_t, rhs_const, pinned, pinned_eff, L_face, R_face, rtol, atol,
                  res_idx, res_S, res_m0, res_den, res_eps, res_Wsum, res_alpha, res_Wirr,
                  C_node0, C_diag, B_res, W_perm, Dz_res, Sc_res, scpiv_res, rhs_z, z_out,
                  J_chem, perm_y, comp_starts, comp_sizes, blk_offsets, single_idx,
                  up_comp_starts, up_row_local, up_col_perm, up_row_orig, up_col_orig,
                  LU_buf, G_buf, P_buf, td_d, td_l, td_u, Lo_blk, Up_blk, x_perm,
                  rhs_tmp, K0, K1, K2, K3, counters):
    counters[3] += 1
    counters[6] += 1
    inv_hg = 1.0 / (step * _GAMMA)
    if not scc_factor(
        J_chem, diag_t, sub_t, sup_t, pinned, inv_hg,
        perm_y, comp_starts, comp_sizes, blk_offsets, single_idx,
        LU_buf, G_buf, P_buf, td_d, td_l, td_u, Lo_blk, Up_blk,
    ):
        return 0, 1e3    # The step is as long as the time of a growth. A large error asks for a shorter one.
    if res_idx.shape[0] > 0:
        res_fill_Dz(J_chem, res_idx, res_eps, res_den, L_face, res_Wsum, inv_hg, Dz_res)
        if not schur_factor_sparse_c(
            J_chem, pinned, perm_y, comp_starts, comp_sizes, blk_offsets, single_idx,
            up_comp_starts, up_row_local, up_col_perm, up_row_orig, up_col_orig,
            LU_buf, G_buf, P_buf, td_d, td_l, td_u, Lo_blk, W_perm, B_res,
            res_idx, C_node0, C_diag, Dz_res, Sc_res, scpiv_res,
        ):
            return 0, 1e3    # The step is as long as the time of a growth. A large error asks for a shorter one.
    rc = _rodas3_stages(
        step, Y, P, PG, ph_row, F0, Fc2, Fc3, F2, F3, Y2, Y3, R2, R3,
        diag_t, sub_t, sup_t, rhs_const, pinned, pinned_eff, L_face, R_face,
        res_idx, res_S, res_m0, res_den, res_alpha, res_Wirr,
        C_node0, C_diag, W_perm, Sc_res, scpiv_res, rhs_z, z_out,
        J_chem, perm_y, comp_starts, comp_sizes, blk_offsets, single_idx,
        up_comp_starts, up_row_local, up_col_perm, up_row_orig, up_col_orig,
        LU_buf, G_buf, P_buf, td_d, td_l, td_u, Lo_blk, x_perm,
        rhs_tmp, K0, K1, K2, K3, counters,
    )
    if rc != 0:
        return rc, np.inf
    return 0, weighted_max_norm_and_update(
        Y, K0, K2, K3, pinned_eff, rtol, atol, _M1, _M3, _M4, Ynew)


@jit
def _init_driver(Y, dt, t0, max_step, P, PG, ph_row, diag_t, sub_t, sup_t, rhs_const,
                 pinned, pinned_eff, L_face, R_face,
                 res_idx, res_S, res_m0, res_den, res_eps, res_alpha, res_Wirr,
                 B_res, C_node0, C_diag,
                 rtol, atol, Fc0, J_chem, F0, counters, step_info, band, Y_read, Y_tan, tan_flag, known, ftmp):
    counters[:] = 0
    counters[10] = -1
    counters[11] = -1
    step_info[0] = np.inf
    step_info[1] = 0.0
    step_info[2] = t0
    step_info[3] = 0.0
    if res_idx.shape[0] > 0:
        res_init_static(sub_t, pinned, res_idx, res_alpha, res_den, R_face, res_Wirr, B_res, C_diag)
    rc = _eval_jac_and_rhs(
        Y, P, PG, ph_row, diag_t, sub_t, sup_t, rhs_const, pinned, L_face, R_face,
        res_idx, res_S, res_m0, res_den, res_eps, res_alpha, res_Wirr,
        B_res, C_node0, Fc0, J_chem, F0, counters, band, Y_read, Y_tan, tan_flag, known, ftmp)
    if rc != 0:
        _set_failure(counters, step_info, rc, t0, dt, -1, -1)
        return 0.0, False
    h, ok = _initial_step_size(Y, F0, pinned_eff, dt, max_step, rtol, atol)
    if not ok:
        _set_failure(counters, step_info, 3, t0, dt, -1, -1)
        return 0.0, False
    return h, True


@jit
def _prepare_jac(fresh_jac, Y, P, PG, ph_row, diag_t, sub_t, sup_t, rhs_const, pinned, L_face, R_face,
                 res_idx, res_S, res_m0, res_den, res_eps, res_alpha, res_Wirr,
                 B_res, C_node0, Fc0, J_chem, F0, counters, band, Y_read, Y_tan, tan_flag, known, ftmp):
    if not fresh_jac:
        return 0
    rc = _eval_jac_and_rhs(
        Y, P, PG, ph_row, diag_t, sub_t, sup_t, rhs_const, pinned, L_face, R_face,
        res_idx, res_S, res_m0, res_den, res_eps, res_alpha, res_Wirr,
        B_res, C_node0, Fc0, J_chem, F0, counters, band, Y_read, Y_tan, tan_flag, known, ftmp)
    known[:] = 0
    return rc


@jit
def _check_floors(Ynew, pinned, floor, res_idx, res_floor):
    vs, vn = violates_floor(Ynew, pinned, floor)
    if vs >= 0 or res_idx.shape[0] == 0:
        return vs, vn
    return violates_reservoir_floor(Ynew, res_idx, res_floor)


@jit
def _handle_nonfinite(stage_rc, consec, t_val, step, counters, step_info):
    counters[1] += 1
    consec += 1
    if consec >= 3:
        code = 5 if stage_rc == 2 else 3
        _set_failure(counters, step_info, code, t_val, step, -1, -1)
        return consec, True
    return consec, False


@jit
def _advance_time(t, step, dt, is_final):
    if is_final:
        return dt
    return t + step


@jit
def monolithic_integrate(
    Y, dt, t0, max_step, P, PG, ph_row,
    diag_t, sub_t, sup_t, rhs_const, pinned, pinned_eff,
    masses, volumes, rate_theta,
    is_transported, bc_top_kind, bc_bot_kind, bc_top_val, bc_bot_val,
    L_face, R_face, q_top, q_bot, exch_weight, exch_c0,
    res_idx, res_S, res_m0, res_den, res_eps, res_Wsum, res_floor,
    res_alpha, res_Wirr, C_node0, C_diag, B_res, W_perm,
    Dz_res, Sc_res, scpiv_res, rhs_z, z_out, dz_accum,
    rtol, atol, floor, max_attempts,
    perm_y, comp_starts, comp_sizes, blk_offsets, single_idx,
    up_comp_starts, up_row_local, up_col_perm, up_row_orig, up_col_orig,
    LU_buf, G_buf, P_buf, td_d, td_l, td_u, Lo_blk, Up_blk, x_perm,
    F0, Fc0, Fc2, Fc3, F2, F3, Y2, Y3, Ynew, K0, K1, K2, K3, w_vec, Cbar, rhs_tmp,
    J_chem, R0, R2, R3, dRw,
    top_flux, top_adv, bot_flux, bot_adv, nonlocal_out, rxn_amounts, rate_amounts,
    counters, step_info,
):
    Y_read, Y_tan = np.empty_like(Y), np.empty_like(Y)
    tan_flag = np.zeros(Y.shape[0], dtype=np.bool_)
    known = np.zeros(Y.shape[0], dtype=np.int64)
    ftmp = np.empty(Y.shape[1])
    rtmp = np.empty(R0.shape[1])
    band = np.empty(Y.shape[1])
    for s in range(Y.shape[1]):
        band[s] = -atol[s] if np.isfinite(floor[s]) else np.nan
    h, ok = _init_driver(
        Y, dt, t0, max_step, P, PG, ph_row, diag_t, sub_t, sup_t, rhs_const,
        pinned, pinned_eff, L_face, R_face,
        res_idx, res_S, res_m0, res_den, res_eps, res_alpha, res_Wirr,
        B_res, C_node0, C_diag,
        rtol, atol, Fc0, J_chem, F0, counters, step_info, band, Y_read, Y_tan, tan_flag, known, ftmp)
    if not ok:
        return
    t = 0.0
    fresh_jac = False
    prev_rejected = False
    consec_nonfinite = 0
    last_vs = -1
    last_vn = -1
    while t < dt:
        step, is_final = _next_step(dt - t, h, max_step)
        lim_rc = _check_limits(step, is_final, t0, t, dt, counters[3], max_attempts)
        if lim_rc != 0:
            _set_failure(counters, step_info, lim_rc, t0 + t, step, last_vs, last_vn)
            return
        jrc = _prepare_jac(
            fresh_jac, Y, P, PG, ph_row, diag_t, sub_t, sup_t, rhs_const, pinned, L_face, R_face,
            res_idx, res_S, res_m0, res_den, res_eps, res_alpha, res_Wirr,
            B_res, C_node0, Fc0, J_chem, F0, counters, band, Y_read, Y_tan, tan_flag, known, ftmp)
        if jrc != 0:
            _set_failure(counters, step_info, jrc, t0 + t, step, -1, -1)
            return
        fresh_jac = False
        stage_rc, err = _attempt_step(
            step, Y, P, PG, ph_row, F0, Fc2, Fc3, F2, F3, Y2, Y3, Ynew, R2, R3,
            diag_t, sub_t, sup_t, rhs_const, pinned, pinned_eff, L_face, R_face, rtol, atol,
            res_idx, res_S, res_m0, res_den, res_eps, res_Wsum, res_alpha, res_Wirr,
            C_node0, C_diag, B_res, W_perm, Dz_res, Sc_res, scpiv_res, rhs_z, z_out,
            J_chem, perm_y, comp_starts, comp_sizes, blk_offsets, single_idx,
            up_comp_starts, up_row_local, up_col_perm, up_row_orig, up_col_orig,
            LU_buf, G_buf, P_buf, td_d, td_l, td_u, Lo_blk, Up_blk, x_perm,
            rhs_tmp, K0, K1, K2, K3, counters)
        if not np.isfinite(err):
            consec_nonfinite, failed = _handle_nonfinite(
                stage_rc, consec_nonfinite, t0 + t, step, counters, step_info)
            if failed:
                return
            prev_rejected, last_vs, last_vn, h = True, -1, -1, 0.2 * step
            continue
        consec_nonfinite = 0
        if err > 1.0:
            counters[1] += 1
            prev_rejected, last_vs, last_vn, h = True, -1, -1, _step_factor_reject(err) * step
            continue
        vs, vn = _check_floors(Ynew, pinned, floor, res_idx, res_floor)
        if vs >= 0:
            counters[1] += 1
            counters[2] += 1
            prev_rejected, last_vs, last_vn, h = True, vs, vn, 0.5 * step
            continue
        _accept_step(
            step, Y, Y2, Y3, Ynew, K0, K1, K2, K3, Fc0, Fc2, Fc3, J_chem, P, PG,
            masses, volumes, rate_theta, R0, R2, R3, dRw,
            is_transported, bc_top_kind, bc_bot_kind, bc_top_val, bc_bot_val,
            L_face, R_face, q_top, q_bot, exch_weight, exch_c0,
            res_idx, res_m0, dz_accum,
            w_vec, Cbar, top_flux, top_adv, bot_flux, bot_adv, nonlocal_out,
            rxn_amounts, rate_amounts, counters, step_info, Y_read, Y_tan, tan_flag, rtmp)
        t = _advance_time(t, step, dt, is_final)
        h = min(_step_factor_accept(err, prev_rejected) * step, max_step)
        fresh_jac, prev_rejected, last_vs, last_vn = True, False, -1, -1
"""
