"""Tests for ODE solvers and sparse matrix creation."""

import warnings
from contextlib import nullcontext
from itertools import product

import pytest
import numpy as np
from numpy.testing import assert_allclose
from scipy.sparse import SparseEfficiencyWarning, csr_array, issparse, spdiags
from scipy.sparse.linalg import spsolve
from scipy.special import erfc, erfcx

from porousmedialab import desolver
from porousmedialab.column import Column
from porousmedialab.desolver import (
    create_template_AL_AR,
    factorize_transport_matrix,
    update_matrices_due_to_bc,
    linear_alg_solver,
    ode_integrate,
    create_ode_function,
    create_rate_function,
    create_vectorized_rate_function,
    create_solver,
    ode_integrate_scipy,
    ode_integrate_vectorized,
    expression_namespace,
    InvalidBoundaryConditionError,
    ODESolverError,
    TransportStabilityWarning,
    transport_diagnostics,
)


@pytest.mark.parametrize("as_array", [False, True])
def test_transport_rhs_reuses_csr_output_and_matches_public_matvec(monkeypatch, as_array):
    if desolver._csr_matvec is None:
        pytest.skip("SciPy does not expose csr_matvec")
    column = Column(length=1.0, dx=0.25, tend=0.02, dt=0.01, w=0.0)
    column.add_species(
        theta=np.linspace(0.4, 0.9, column.N), name='A', D=0.5,
        init_conc=np.linspace(0.2, 0.9, column.N),
        bc_top_value=0.3, bc_top_type='dirichlet',
        bc_bot_value=0.7, bc_bot_type='dirichlet')
    if as_array:
        column.A.AR = csr_array(column.A.AR)
    expected = column.A.AR @ column.profiles['A']
    first_rhs = column.A.B
    first_rhs.fill(np.nan)

    def unexpected_public_matvec(*args):
        pytest.fail("Compatible CSR input reached the public matvec")

    monkeypatch.setattr(type(column.A.AR), "__matmul__", unexpected_public_matvec)
    column.update_matrices_due_to_bc('A', 0)

    assert column.A.B is first_rhs
    assert column.A.B.tobytes() == expected.tobytes()


@pytest.mark.parametrize("reason", [
    "missing_kernel", "kernel_type_error", "kernel_value_error", "array_kernel_error",
    "csc", "float32", "strided_profile", "strided_data", "mixed_index_widths",
    "byte_swapped_profile", "byte_swapped_data", "readonly_profile", "readonly_data",
    "readonly_out", "identical_out", "overlapping_out",
])
def test_transport_matvec_falls_back_to_public_matvec(monkeypatch, reason):
    matrix, profile, out = _csr_fallback_inputs(reason)
    _patch_csr_kernel_for_fallback(monkeypatch, reason)
    expected = matrix @ profile
    previous_profile = profile.copy()

    actual = desolver._transport_matvec(matrix, profile, out)

    assert actual is not out
    assert actual.dtype == expected.dtype
    assert actual.tobytes() == expected.tobytes()
    np.testing.assert_array_equal(profile, previous_profile)


def _csr_fallback_inputs(reason):
    _, matrix = create_template_AL_AR(
        np.linspace(0.4, 0.9, 5), 0.5, 0.0, 'dirichlet', 'dirichlet', 0.01, 0.25, 5)
    profile = np.linspace(0.2, 0.9, 10)
    if reason == "array_kernel_error":
        matrix = csr_array(matrix)
    if reason == "csc":
        matrix = matrix.tocsc()
    if reason == "float32":
        matrix = matrix.astype(np.float32)
    if reason == "strided_data":
        backing = np.empty(2 * matrix.data.size)
        backing[::2] = matrix.data
        matrix.data = backing[::2]
    if reason == "mixed_index_widths":
        matrix.indices = matrix.indices.astype(np.int32)
        matrix.indptr = matrix.indptr.astype(np.int64)
    if reason == "byte_swapped_data":
        matrix.data = matrix.data.astype(np.dtype('f8').newbyteorder('S'))
    if reason == "readonly_data":
        matrix.data.flags.writeable = False
    profile, out = _csr_fallback_vectors(profile, reason)
    return matrix, profile, out


def _csr_fallback_vectors(profile, reason):
    profile = profile[::2] if reason == "strided_profile" else profile[:5].copy()
    out = np.empty(5)
    if reason == "byte_swapped_profile":
        profile = profile.astype(np.dtype('f8').newbyteorder('S'))
    if reason == "readonly_profile":
        profile.flags.writeable = False
    if reason == "readonly_out":
        out.flags.writeable = False
    if reason == "identical_out":
        out = profile
    if reason == "overlapping_out":
        backing = np.arange(6.0)
        profile, out = backing[:-1], backing[1:]
    return profile, out


def _patch_csr_kernel_for_fallback(monkeypatch, reason):
    if reason == "missing_kernel":
        monkeypatch.setattr(desolver, "_csr_matvec", None)
        return
    kernel_errors = {
        "kernel_type_error": TypeError,
        "kernel_value_error": ValueError,
        "array_kernel_error": TypeError,
    }

    def kernel(*args):
        error = kernel_errors.get(reason)
        if error is None:
            pytest.fail("Incompatible input reached the CSR kernel")
        args[-1][0] = np.nan  # Simulate a kernel failure after a partial write.
        raise error("Unsupported CSR kernel call")

    monkeypatch.setattr(desolver, "_csr_matvec", kernel)


def test_direct_boundary_updates_return_independent_rhs_arrays():
    phi = np.ones(3)
    dt = 0.125
    _, AR = create_template_AL_AR(phi, 1, 0, 'flux', 'flux', dt, 1, 3)
    profile = np.array([1.0, 3.0, 2.0])
    _, first = update_matrices_due_to_bc(AR, profile, phi, 1, 0, 'flux', 0, 'flux', 0, dt, 1, 3)
    _, second = update_matrices_due_to_bc(AR, profile, phi, 1, 0, 'flux', 2, 'flux', 3, dt, 1, 3)
    assert not np.shares_memory(first, second)
    np.testing.assert_array_equal(first, AR @ profile)
    np.testing.assert_array_equal(second, AR @ profile + [0.5, 0.0, 0.75])


class TestCreateTemplateALAR:
    """Tests for the sparse matrix creation function."""

    def test_returns_sparse_matrices(self):
        """AL and AR should be sparse matrices."""
        phi = np.ones(10)
        AL, AR = create_template_AL_AR(
            phi, diff_coef=1.0, adv_coef=0.0,
            bc_top_type='dirichlet', bc_bot_type='dirichlet',
            dt=0.01, dx=0.1, N=10
        )
        assert issparse(AL)
        assert issparse(AR)

    def test_matrix_shape(self):
        """AL and AR should be NxN matrices."""
        N = 15
        phi = np.ones(N)
        AL, AR = create_template_AL_AR(
            phi, diff_coef=1.0, adv_coef=0.0,
            bc_top_type='dirichlet', bc_bot_type='dirichlet',
            dt=0.01, dx=0.1, N=N
        )
        assert AL.shape == (N, N)
        assert AR.shape == (N, N)

    def test_dirichlet_dirichlet_bc(self):
        """Test Dirichlet BCs at both boundaries."""
        phi = np.ones(5)
        AL, AR = create_template_AL_AR(
            phi, diff_coef=1.0, adv_coef=0.0,
            bc_top_type='dirichlet', bc_bot_type='dirichlet',
            dt=0.01, dx=0.1, N=5
        )
        # For Dirichlet, boundary rows should have identity-like structure
        AL_dense = AL.toarray()
        assert AL_dense[0, 1] == 0  # No coupling to neighbor
        assert AL_dense[-1, -2] == 0

    def test_neumann_neumann_bc(self):
        """Test Neumann (flux) BCs at both boundaries."""
        phi = np.ones(5)
        AL, AR = create_template_AL_AR(
            phi, diff_coef=1.0, adv_coef=0.0,
            bc_top_type='neumann', bc_bot_type='neumann',
            dt=0.01, dx=0.1, N=5
        )
        # For Neumann, boundary rows have different structure
        AL_dense = AL.toarray()
        assert AL_dense[0, 1] != 0  # Coupling exists
        assert AL_dense[-1, -2] != 0

    def test_mixed_bc_dirichlet_neumann(self):
        """Test mixed BCs: Dirichlet top, Neumann bottom."""
        phi = np.ones(5)
        AL, AR = create_template_AL_AR(
            phi, diff_coef=1.0, adv_coef=0.0,
            bc_top_type='dirichlet', bc_bot_type='neumann',
            dt=0.01, dx=0.1, N=5
        )
        AL_dense = AL.toarray()
        assert AL_dense[0, 1] == 0  # Dirichlet at top
        assert AL_dense[-1, -2] != 0  # Neumann at bottom

    def test_constant_bc_alias(self):
        """'constant' should be treated same as 'dirichlet'."""
        phi = np.ones(5)
        AL1, AR1 = create_template_AL_AR(
            phi, diff_coef=1.0, adv_coef=0.0,
            bc_top_type='dirichlet', bc_bot_type='dirichlet',
            dt=0.01, dx=0.1, N=5
        )
        AL2, AR2 = create_template_AL_AR(
            phi, diff_coef=1.0, adv_coef=0.0,
            bc_top_type='constant', bc_bot_type='constant',
            dt=0.01, dx=0.1, N=5
        )
        assert_allclose(AL1.toarray(), AL2.toarray())
        assert_allclose(AR1.toarray(), AR2.toarray())

    def test_flux_bc_alias(self):
        """'flux' should be treated same as 'neumann'."""
        phi = np.ones(5)
        AL1, AR1 = create_template_AL_AR(
            phi, diff_coef=1.0, adv_coef=0.0,
            bc_top_type='neumann', bc_bot_type='neumann',
            dt=0.01, dx=0.1, N=5
        )
        AL2, AR2 = create_template_AL_AR(
            phi, diff_coef=1.0, adv_coef=0.0,
            bc_top_type='flux', bc_bot_type='flux',
            dt=0.01, dx=0.1, N=5
        )
        assert_allclose(AL1.toarray(), AL2.toarray())
        assert_allclose(AR1.toarray(), AR2.toarray())

    def test_invalid_top_bc_raises_error(self):
        """Invalid top BC type should raise InvalidBoundaryConditionError."""
        phi = np.ones(5)
        with pytest.raises(InvalidBoundaryConditionError, match="top boundary"):
            create_template_AL_AR(
                phi, diff_coef=1.0, adv_coef=0.0,
                bc_top_type='invalid', bc_bot_type='dirichlet',
                dt=0.01, dx=0.1, N=5
            )

    def test_invalid_bot_bc_raises_error(self):
        """Invalid bottom BC type should raise InvalidBoundaryConditionError."""
        phi = np.ones(5)
        with pytest.raises(InvalidBoundaryConditionError, match="bottom boundary"):
            create_template_AL_AR(
                phi, diff_coef=1.0, adv_coef=0.0,
                bc_top_type='dirichlet', bc_bot_type='invalid',
                dt=0.01, dx=0.1, N=5
            )

    def test_advection_affects_matrices(self):
        """Non-zero advection should change matrix structure."""
        phi = np.ones(5)
        AL0, AR0 = create_template_AL_AR(
            phi, diff_coef=1.0, adv_coef=0.0,
            bc_top_type='dirichlet', bc_bot_type='dirichlet',
            dt=0.01, dx=0.1, N=5
        )
        AL1, AR1 = create_template_AL_AR(
            phi, diff_coef=1.0, adv_coef=1.0,
            bc_top_type='dirichlet', bc_bot_type='dirichlet',
            dt=0.01, dx=0.1, N=5
        )
        # Matrices should differ when advection is present
        assert not np.allclose(AL0.toarray(), AL1.toarray())

    def test_variable_porosity(self):
        """Variable porosity should be handled correctly."""
        phi = np.linspace(0.5, 1.0, 10)
        AL, AR = create_template_AL_AR(
            phi, diff_coef=1.0, adv_coef=0.0,
            bc_top_type='dirichlet', bc_bot_type='dirichlet',
            dt=0.01, dx=0.1, N=10
        )
        # Should not raise an error
        assert AL.shape == (10, 10)


class TestConservativeVariablePorosity:
    """Conservation, accuracy, and compatibility of finite-volume transport."""

    length = 10.0
    x = np.linspace(0.0, length, 51)
    dx = x[1] - x[0]
    boundary_pairs = [
        ('flux', 'flux'), ('dirichlet', 'flux'),
        ('flux', 'dirichlet'), ('dirichlet', 'dirichlet'),
    ]

    @pytest.fixture(params=['compaction', 'layered', 'random'])
    def phi(self, request):
        if request.param == 'compaction':
            return 0.7 + 0.25 * np.exp(-0.5 * self.x)
        if request.param == 'layered':
            return np.where(self.x < 4.1, 0.9, 0.1)
        return np.random.default_rng(1).uniform(0.05, 0.95, self.x.size)

    @staticmethod
    def _weights(n):
        weights = np.ones(n)
        weights[[0, -1]] = 0.5
        return weights

    def _mass(self, phi, concentration, dx):
        return dx * np.dot(self._weights(phi.size) * phi, concentration)

    def _step(self, phi, initial, *, top='flux', bot='flux',
              bc_top=0.0, bc_bot=0.0, w=0.0, dt=0.002, dx=None, steps=500):
        if dx is None:
            dx = self.dx
        n = phi.size
        AL, AR = create_template_AL_AR(phi, 1.0, w, top, bot, dt, dx, n)
        solver = factorize_transport_matrix(AL)
        concentration = initial.copy()
        for _ in range(steps):
            _, rhs = update_matrices_due_to_bc(
                AR, concentration, phi, 1.0, w, top, bc_top, bot, bc_bot, dt, dx, n
            )
            concentration = solver.solve(rhs)
        return concentration

    def test_uniform_concentration_preserved(self, phi):
        concentration = self._step(phi, np.ones_like(phi))
        assert_allclose(concentration, 1.0, rtol=0, atol=1e-12)

    def test_bulk_mass_conserved(self, phi):
        initial = 1 + 0.5 * np.cos(self.x) + np.exp(-(self.x - 3) ** 2)
        concentration = self._step(phi, initial)
        initial_mass = self._mass(phi, initial, self.dx)
        assert abs(self._mass(phi, concentration, self.dx) - initial_mass) <= 1e-12 * initial_mass

    def test_flux_boundary_mass_budget(self, phi):
        initial = 1 + 0.5 * np.cos(self.x)
        bc_top, bc_bot, dt, steps = 0.3, -0.1, 0.002, 500
        concentration = self._step(phi, initial, bc_top=bc_top, bc_bot=bc_bot, dt=dt, steps=steps)
        initial_mass = self._mass(phi, initial, self.dx)
        mass_change = self._mass(phi, concentration, self.dx) - initial_mass
        expected_change = (bc_top + bc_bot) * dt * steps
        assert abs(mass_change - expected_change) <= 1e-11 * initial_mass

    def _assert_diffusion_identities(self, AL, AR, phi, *, closed):
        left, right = AL.toarray(), AR.toarray()
        for matrix in (left, right):
            assert_allclose(matrix.sum(axis=1), phi, rtol=0, atol=1e-14)
        if closed:
            weights = self._weights(phi.size)
            for matrix in (left, right):
                assert_allclose(weights @ matrix, weights * phi, rtol=0, atol=1e-14)
            weighted_diffusion = weights[:, None] * (left - np.diag(phi))
            assert_allclose(weighted_diffusion, weighted_diffusion.T, rtol=0, atol=1e-14)

    @pytest.mark.parametrize('top,bot', boundary_pairs)
    def test_row_and_weighted_column_sums(self, top, bot):
        phi = np.random.default_rng(1).uniform(0.05, 0.95, self.x.size)
        AL, AR = create_template_AL_AR(phi, 1.0, 0.0, top, bot, 0.002, self.dx, phi.size)
        self._assert_diffusion_identities(AL, AR, phi, closed=top == bot == 'flux')

    def test_two_node_grid_conserves(self):
        phi = np.array([0.8, 0.3])
        AL, AR = create_template_AL_AR(phi, 1.0, 0.0, 'flux', 'flux', 0.01, 0.5, 2)
        self._assert_diffusion_identities(AL, AR, phi, closed=True)

    def test_harmonic_face_exact_for_layered_steady_state(self):
        x = np.linspace(0, 6.0, 16)
        dx = x[1] - x[0]
        interface = (x[6] + x[7]) / 2
        upper_phi, lower_phi = 0.9, 0.3
        phi = np.where(x < interface, upper_phi, lower_phi)
        AL, AR = create_template_AL_AR(phi, 1.0, 0.0, 'dirichlet', 'dirichlet', 0.01, dx, x.size)
        steady = (AL - AR).toarray()
        steady[[0, -1], :] = 0
        steady[0, 0] = steady[-1, -1] = 1
        rhs = np.zeros_like(x)
        rhs[0] = 1.0
        concentration = np.linalg.solve(steady, rhs)

        # The concentration drop is proportional to the resistance to depth x.
        resistance = np.minimum(x, interface) / upper_phi + np.maximum(x - interface, 0) / lower_phi
        expected = 1 - resistance / resistance[-1]
        assert_allclose(concentration, expected, rtol=0, atol=1e-12)

    @pytest.mark.parametrize('boundary', ['dirichlet', 'flux'], ids=['dirichlet', 'zero_flux'])
    def test_variable_porosity_convergence_order(self, boundary):
        compaction, duration = 0.15, 2.0
        mu = np.pi / self.length
        decay = mu ** 2 + compaction ** 2 / 4
        errors = []
        mass_errors = []
        for n in (17, 33, 65):
            x = np.linspace(0, self.length, n)
            dx = x[1] - x[0]
            steps = round(duration / (0.05 * dx))
            phi = 0.9 * np.exp(-compaction * x)
            envelope = np.exp(compaction * x / 2)
            if boundary == 'dirichlet':
                mode = envelope * np.sin(mu * x)
                offset = 0.0
            else:
                mode = envelope * (np.cos(mu * x) - compaction / (2 * mu) * np.sin(mu * x))
                offset = 1.0
            initial = offset + 0.5 * mode
            concentration = self._step(
                phi, initial, top=boundary, bot=boundary, dt=duration / steps, dx=dx, steps=steps
            )
            expected = offset + 0.5 * np.exp(-decay * duration) * mode
            errors.append(np.max(np.abs(concentration - expected)))
            if boundary == 'flux':
                initial_mass = self._mass(phi, initial, dx)
                mass_errors.append(abs(self._mass(phi, concentration, dx) - initial_mass) / initial_mass)
        errors = np.asarray(errors)
        assert np.all(np.log2(errors[:-1] / errors[1:]) > 1.9)
        if boundary == 'flux':
            assert max(mass_errors) <= 1e-12

    @pytest.mark.parametrize('boundary', ['dirichlet', 'flux'], ids=['dirichlet', 'zero_flux'])
    def test_constant_porosity_convergence_order_dx(self, boundary):
        duration = 2.0
        mu = np.pi / self.length
        errors = []
        for n in (11, 21, 41):
            x = np.linspace(0, self.length, n)
            dx = x[1] - x[0]
            steps = round(duration / (0.02 * dx ** 2))
            if boundary == 'dirichlet':
                offset, mode = 0.0, np.sin(mu * x)
            else:
                offset, mode = 1.0, np.cos(mu * x)
            concentration = self._step(
                np.full(n, 0.8), offset + mode, top=boundary, bot=boundary,
                dt=duration / steps, dx=dx, steps=steps
            )
            expected = offset + np.exp(-mu ** 2 * duration) * mode
            errors.append(np.max(np.abs(concentration - expected)))
        errors = np.asarray(errors)
        assert np.all(np.log2(errors[:-1] / errors[1:]) > 1.9)

    @pytest.mark.parametrize('boundary', ['dirichlet', 'flux'], ids=['dirichlet', 'zero_flux'])
    def test_constant_porosity_convergence_order_dt(self, boundary):
        duration = 2.0
        x = np.linspace(0, self.length, 41)
        dx = x[1] - x[0]
        mu = np.pi / self.length
        if boundary == 'dirichlet':
            offset, mode = 0.0, np.sin(mu * x)
        else:
            offset, mode = 1.0, np.cos(mu * x)
        # The semi-discrete eigenvalue isolates time error from spatial error.
        decay = 4 / dx ** 2 * np.sin(mu * dx / 2) ** 2
        expected = offset + np.exp(-decay * duration) * mode
        errors = []
        for steps in (5, 10, 20, 40):
            concentration = self._step(
                np.full(x.size, 0.8), offset + mode, top=boundary, bot=boundary,
                dt=duration / steps, dx=dx, steps=steps
            )
            errors.append(np.max(np.abs(concentration - expected)))
        errors = np.asarray(errors)
        assert np.all(np.log2(errors[:-1] / errors[1:]) > 1.9)

    @pytest.mark.parametrize('top,bot,w', [
        (top, bot, 0.0) for top, bot in boundary_pairs
    ] + [('dirichlet', 'dirichlet', 0.7)])
    def test_constant_porosity_matrices_match_legacy_formula(self, top, bot, w):
        n, diffusion, dt, dx = 9, 1.3, 0.004, 0.2
        phi = np.full(n, 0.37)
        s = phi * diffusion * dt / dx / dx
        q = phi * w * dt / dx
        legacy_al = spdiags(
            [-s / 2 - q / 4, phi + s, -s / 2 + q / 4], [-1, 0, 1], n, n, format='csr'
        )
        legacy_ar = spdiags(
            [s / 2 + q / 4, phi - s, s / 2 - q / 4], [-1, 0, 1], n, n, format='csr'
        )
        for matrix, sign in ((legacy_al, 1), (legacy_ar, -1)):
            for boundary, node, neighbour in ((top, 0, 1), (bot, -1, -2)):
                if boundary == 'dirichlet':
                    matrix[node, node] = phi[node]
                    matrix[node, neighbour] = 0
                else:
                    matrix[node, node] = phi[node] + sign * s[node]
                    matrix[node, neighbour] = -sign * s[node]
        AL, AR = create_template_AL_AR(phi, diffusion, w, top, bot, dt, dx, n)
        for matrix, legacy in ((AL, legacy_al), (AR, legacy_ar)):
            assert type(matrix) is type(legacy)
            assert np.array_equal(matrix.toarray(), legacy.toarray())
            assert np.array_equal(matrix.indices, legacy.indices)
            assert np.array_equal(matrix.indptr, legacy.indptr)

    def test_uniform_preserved_when_phi_w_constant(self):
        phi = 0.7 + 0.25 * np.exp(-0.5 * self.x)
        concentration = self._step(
            phi, np.ones_like(phi), top='dirichlet', bot='dirichlet',
            bc_top=1.0, bc_bot=1.0, w=0.35 / phi
        )
        assert_allclose(concentration, 1.0, rtol=0, atol=1e-12)


ADVECTIVE_FLUX_PAIRS = [
    ('danckwerts', 'danckwerts'), ('neumann', 'neumann'),
    ('danckwerts', 'neumann'), ('neumann', 'danckwerts'),
]
POROSITY_PROFILES = {
    'constant': lambda x: np.full_like(x, 0.6),
    'compaction': lambda x: 0.3 + 0.6 * np.exp(-x / 3),
}


def _cell_widths(n, dx):
    h = np.full(n, dx)
    h[[0, -1]] /= 2
    return h


def _transport_history(phi, D, w, top, g_top, bot, g_bot, dt, dx, c0, steps):
    n = phi.size
    AL, AR = create_template_AL_AR(phi, D, w, top, bot, dt, dx, n)
    lu = factorize_transport_matrix(AL)
    c = np.array(c0, dtype=float)
    history = [c.copy()]
    for _ in range(steps):
        c, B = update_matrices_due_to_bc(AR, c, phi, D, w, top, g_top, bot, g_bot, dt, dx, n)
        c = lu.solve(B)
        history.append(c.copy())
    return np.array(history).T


def _steady_transport(phi, D, w, top, g_top, bot, g_bot, dx):
    """Solve AL c = AR c + forcing directly (dt cancels)."""
    n = phi.size
    AL, AR = create_template_AL_AR(phi, D, w, top, bot, 1.0, dx, n)
    _, forcing = update_matrices_due_to_bc(
        AR * 0, np.zeros(n), phi, D, w, top, g_top, bot, g_bot, 1.0, dx, n)
    K = (AL - AR).tolil()
    for kind, node, value in ((top, 0, g_top), (bot, -1, g_bot)):
        if kind == 'dirichlet':
            K[node, :] = 0
            K[node, node] = 1
            forcing[node] = value
    return spsolve(K.tocsr(), forcing)


class TestAdvectiveFluxBoundaries:

    @pytest.mark.parametrize('w,kind,reference', [
        pytest.param(0.0, 'danckwerts', 'neumann', id='zero-advection'),
        (0.7, 'flux', 'neumann'),
        (0.7, 'total_flux', 'danckwerts'),
        (0.7, 'DANCKWERTS', 'danckwerts'),
    ])
    def test_equivalent_flux_conditions(self, w, kind, reference):
        x = np.linspace(0, 4, 17)
        phi = POROSITY_PROFILES['compaction'](x)
        systems = []
        for boundary in (kind, reference):
            AL, AR = create_template_AL_AR(
                phi, 1.3, w, boundary, boundary, 0.01, 0.25, x.size
            )
            _, B = update_matrices_due_to_bc(
                AR, np.cos(x), phi, 1.3, w, boundary, 0.3, boundary, -0.1, 0.01, 0.25, x.size
            )
            systems.append((AL.toarray(), AR.toarray(), B))
        for actual, expected in zip(*systems):
            np.testing.assert_array_equal(actual, expected)

    @pytest.mark.parametrize('w_scale', [0.7, -0.7, 8.0])
    @pytest.mark.parametrize('theta', sorted(POROSITY_PROFILES))
    def test_closed_danckwerts_weighted_column_sums(self, theta, w_scale):
        x = np.linspace(0, 4, 17)
        phi = POROSITY_PROFILES[theta](x)
        w = w_scale * (1 + 0.5 * np.sin(3 * x))
        with pytest.warns(TransportStabilityWarning) if w_scale == 8.0 else nullcontext():
            AL, AR = create_template_AL_AR(
                phi, 1.0, w, 'danckwerts', 'danckwerts', 0.01, 0.25, 17)
        h = _cell_widths(17, 0.25)
        assert_allclose(h @ AL.toarray(), h * phi, rtol=0, atol=1e-14)
        assert_allclose(h @ AR.toarray(), h * phi, rtol=0, atol=1e-14)

    @pytest.mark.parametrize('top,bot', ADVECTIVE_FLUX_PAIRS)
    @pytest.mark.parametrize('peclet', [0.5, 2.5, -2.5])
    @pytest.mark.parametrize('theta,n,steps', [
        ('constant', 41, 200), ('compaction', 41, 200), ('compaction', 2, 50),
    ])
    def test_discrete_mass_identity(self, theta, n, steps, peclet, top, bot):
        dx, dt, D = 0.25, 0.01, 1.0
        x = np.arange(n) * dx
        phi = POROSITY_PROFILES[theta](x)
        w = peclet * D / dx * (1 + 0.3 * np.sin(x))
        g_top, g_bot = 0.3, -0.1
        with pytest.warns(TransportStabilityWarning) if abs(peclet) == 2.5 else nullcontext():
            C = _transport_history(
                phi, D, w, top, g_top, bot, g_bot, dt, dx, 1 + np.cos(x) ** 2, steps)
        mass = (_cell_widths(n, dx) * phi) @ C
        influx = np.full(steps, g_top + g_bot)
        if top == 'neumann':
            influx += phi[0] * w[0] * (C[0, 1:] + C[0, :-1]) / 2
        if bot == 'neumann':
            influx -= phi[-1] * w[-1] * (C[-1, 1:] + C[-1, :-1]) / 2
        assert_allclose(np.diff(mass), dt * influx, rtol=0, atol=1e-12 * mass[0])

    @pytest.mark.parametrize('peclet', [0.5, 2.5, -2.5])
    def test_open_neumann_boundaries_pass_a_uniform_profile(self, peclet):
        x = np.linspace(0, 10, 41)
        phi = POROSITY_PROFILES['compaction'](x)
        w = peclet / 0.25 / phi * phi[0]          # constant theta*w
        with pytest.warns(TransportStabilityWarning) if abs(peclet) == 2.5 else nullcontext():
            C = _transport_history(
                phi, 1.0, w, 'neumann', 0.0, 'neumann', 0.0, 0.01, 0.25, np.ones(41), 500)
        assert_allclose(C[:, -1], 1.0, rtol=0, atol=1e-12)

    @pytest.mark.parametrize('peclet', [0.03, 1.25, 12.5])
    def test_danckwerts_inlet_with_neumann_outlet_has_a_uniform_steady_state(self, peclet):
        dx, theta, D, g = 0.25, 0.8, 1.0, 10.0
        w = peclet * D / dx
        with pytest.warns(TransportStabilityWarning) if peclet == 12.5 else nullcontext():
            c = _steady_transport(np.full(41, theta), D, w, 'danckwerts', g, 'neumann', 0.0, dx)
        assert_allclose(c, g / (theta * w), rtol=1e-10)

    @pytest.mark.parametrize('kind,w', [('danckwerts', 0.5), ('danckwerts', -0.5),
                                        ('neumann', 0.5), ('neumann', -0.5)])
    def test_constant_theta_steady_state_is_second_order(self, kind, w):
        L, D, theta, g = 2.0, 1.0, 0.8, 1.0
        errors = []
        for n in (21, 41, 81):
            x = np.linspace(0, L, n)
            c = _steady_transport(np.full(n, theta), D, w, kind, g, 'dirichlet', 0.0, x[1])
            if kind == 'danckwerts':
                exact = g / (theta * w) * (1 - np.exp(w * (x - L) / D))
            else:
                exact = g / (theta * w) * (np.exp(w * L / D) - np.exp(w * x / D))
            errors.append(np.max(np.abs(c - exact)) / np.max(np.abs(exact)))
        orders = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
        assert np.all(orders > 1.9), (errors, orders)
        assert errors[-1] < 1e-4

    @pytest.mark.parametrize('kind', ['neumann', 'danckwerts'])
    @pytest.mark.parametrize('w', [-0.5, 3.0])
    @pytest.mark.parametrize('g', [0.0, 0.4])
    def test_variable_theta_steady_state_is_second_order(self, kind, w, g):
        """theta*w varies at the boundary: a ghost-node row is first order here."""
        L, D, a, b, c_bot = 4.0, 1.0, 0.9, 0.5, 1.0
        k = b - w / D

        def integral(s):
            return np.expm1(k * s) / (a * k)

        advected = a * w if kind == 'neumann' else 0.0     # J = g + advected * C(0)
        c_top = ((c_bot * np.exp(-w * L / D) + g * integral(L) / D)
                 / (1 - advected * integral(L) / D))
        errors = []
        for n in (41, 81, 161):
            x = np.linspace(0, L, n)
            exact = np.exp(w * x / D) * (c_top - (g + advected * c_top) / D * integral(x))
            c = _steady_transport(a * np.exp(-b * x), D, w, kind, g, 'dirichlet', c_bot, x[1])
            errors.append(np.max(np.abs(c - exact)) / np.max(np.abs(exact)))
        orders = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
        assert np.all(orders > 1.9), (errors, orders)

    @pytest.mark.parametrize('top,bot', ADVECTIVE_FLUX_PAIRS + [
        ('dirichlet', 'neumann'), ('danckwerts', 'dirichlet'),
    ])
    def test_top_and_bottom_are_mirror_images(self, top, bot):
        x = np.linspace(0, 5, 21)
        phi = POROSITY_PROFILES['compaction'](x)
        w = 1.5 * (1 + 0.3 * np.sin(x))
        c0 = 1 + np.cos(x) ** 2
        a = _transport_history(phi, 1.0, w, top, 0.3, bot, 0.2, 0.01, 0.25, c0, 100)[:, -1]
        b = _transport_history(
            phi[::-1], 1.0, -w[::-1], bot, 0.2, top, 0.3, 0.01, 0.25, c0[::-1], 100
        )[:, -1]
        assert_allclose(a, b[::-1], rtol=0, atol=1e-13)

    @pytest.mark.parametrize('w,D', [(1.0, 0.5), (1.0, 0.04)])
    def test_third_type_inlet_transient(self, w, D):
        """Compare to case A2 of van Genuchten and Alves (1982), up to cell Pe 2.5."""
        L, tend, theta, c_in = 20.0, 5.0, 0.6, 1.0
        errors = []
        for n in (201, 401, 801):
            x = np.linspace(0, L, n)
            dx = x[1]
            steps = int(round(tend / (0.25 * dx / w)))
            dt = tend / steps
            g = theta * w * c_in
            # The coarsest grid with D=0.04 has Peclet 2.5.
            with pytest.warns(TransportStabilityWarning) if n == 201 and D == 0.04 else nullcontext():
                C = _transport_history(
                    np.full(n, theta), D, w, 'danckwerts', g, 'neumann', 0.0,
                    dt, dx, np.zeros(n), steps)
            z = (x + w * tend) / (2 * np.sqrt(D * tend))
            gauss = np.exp(-(x - w * tend) ** 2 / (4 * D * tend))
            exact = c_in * (0.5 * erfc((x - w * tend) / (2 * np.sqrt(D * tend)))
                            + np.sqrt(w * w * tend / (np.pi * D)) * gauss
                            - 0.5 * (1 + w * x / D + w * w * tend / D) * gauss * erfcx(z))
            errors.append(np.max(np.abs(C[:, -1] - exact)))
            mass = (_cell_widths(n, dx) * theta) @ C[:, -1]
            assert_allclose(mass, g * tend, rtol=1e-11)
        orders = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
        assert np.all(orders > 1.9), (errors, orders)

    def test_time_stepping_is_second_order_with_advection(self):
        x = np.linspace(0, 5, 41)
        phi = POROSITY_PROFILES['compaction'](x)
        c0 = np.exp(-(x - 1.5) ** 2)
        runs = {
            n: _transport_history(
                phi, 1.0, 1.0, 'danckwerts', 0.5, 'neumann', 0.0, 1.0 / n, 0.125, c0, n
            )[:, -1]
            for n in (16, 32, 64, 1024)
        }
        errors = [np.max(np.abs(runs[n] - runs[1024])) for n in (16, 32, 64)]
        orders = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
        assert np.all(orders > 1.9), (errors, orders)

    def test_invalid_type_message_lists_the_total_flux_kind(self):
        with pytest.raises(InvalidBoundaryConditionError, match="'danckwerts', 'total_flux'"):
            create_template_AL_AR(np.ones(5), 1.0, 0.0, 'robin', 'flux', 0.01, 0.1, 5)


class TestUpdateMatricesDueToBc:
    """Tests for boundary condition application to matrices."""

    def test_dirichlet_dirichlet_updates(self):
        """Test that Dirichlet BC values are applied to profile."""
        phi = np.ones(5)
        AL, AR = create_template_AL_AR(
            phi, diff_coef=1.0, adv_coef=0.0,
            bc_top_type='dirichlet', bc_bot_type='dirichlet',
            dt=0.01, dx=0.1, N=5
        )
        profile = np.zeros(5)
        profile, B = update_matrices_due_to_bc(
            AR, profile, phi, diff_coef=1.0, adv_coef=0.0,
            bc_top_type='dirichlet', bc_top=1.0,
            bc_bot_type='dirichlet', bc_bot=0.5,
            dt=0.01, dx=0.1, N=5
        )
        assert profile[0] == 1.0
        assert profile[-1] == 0.5

    def test_returns_b_vector(self):
        """Update should return a B vector for linear solve."""
        phi = np.ones(5)
        AL, AR = create_template_AL_AR(
            phi, diff_coef=1.0, adv_coef=0.0,
            bc_top_type='dirichlet', bc_bot_type='dirichlet',
            dt=0.01, dx=0.1, N=5
        )
        profile = np.ones(5)
        profile, B = update_matrices_due_to_bc(
            AR, profile, phi, diff_coef=1.0, adv_coef=0.0,
            bc_top_type='dirichlet', bc_top=1.0,
            bc_bot_type='dirichlet', bc_bot=0.0,
            dt=0.01, dx=0.1, N=5
        )
        assert len(B) == 5


class TestLinearAlgSolver:
    """Tests for the sparse linear algebra solver."""

    def test_identity_system(self):
        """Solving Ax=b with A=I should give x=b."""
        from scipy.sparse import eye
        A = eye(5, format='csr')
        b = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        x = linear_alg_solver(A, b)
        assert_allclose(x, b)

    def test_simple_system(self):
        """Test a simple tridiagonal system."""
        from scipy.sparse import diags
        # Create a simple diagonally dominant matrix
        A = diags([[-1]*4, [4]*5, [-1]*4], [-1, 0, 1], format='csr')
        b = np.ones(5)
        x = linear_alg_solver(A, b)
        # Verify Ax = b
        assert_allclose(A.dot(x), b, rtol=1e-10)


class TestOdeIntegrateRK4:
    """Tests for RK4 ODE integration."""

    def test_exponential_decay(self, simple_ode_system):
        """RK4 should accurately integrate exponential decay dC/dt = -kC."""
        C0 = dict(simple_ode_system['C0'])
        coef = simple_ode_system['coef']
        rates = simple_ode_system['rates']
        dcdt = simple_ode_system['dcdt']
        dt = simple_ode_system['dt']
        T = simple_ode_system['T']

        time = np.linspace(0, T, int(T / dt) + 1)
        num_sol = np.array([C0['C']])

        for i in range(1, len(time)):
            C_new, _, _ = ode_integrate(C0, dcdt, rates, coef, dt, solver='rk4')
            C0['C'] = C_new['C']
            num_sol = np.append(num_sol, C_new['C'])

        # Compare to analytical: C(t) = C0 * exp(-k*t)
        analytical = 1.0 * np.exp(-coef['k'] * time)
        assert_allclose(num_sol, analytical, rtol=1e-4)

    def test_rk4_returns_three_values(self, simple_ode_system):
        """RK4 should return C_new, rates_per_element, rates_per_rate."""
        C0 = simple_ode_system['C0']
        coef = simple_ode_system['coef']
        rates = simple_ode_system['rates']
        dcdt = simple_ode_system['dcdt']
        dt = simple_ode_system['dt']

        result = ode_integrate(C0, dcdt, rates, coef, dt, solver='rk4')
        assert len(result) == 3
        C_new, rates_per_elem, rates_per_rate = result
        assert 'C' in C_new
        assert 'C' in rates_per_elem
        assert 'R' in rates_per_rate

    def test_rk4_preserves_keys(self, simple_ode_system):
        """RK4 output should have same keys as input."""
        C0 = simple_ode_system['C0']
        coef = simple_ode_system['coef']
        rates = simple_ode_system['rates']
        dcdt = simple_ode_system['dcdt']
        dt = simple_ode_system['dt']

        C_new, _, _ = ode_integrate(C0, dcdt, rates, coef, dt, solver='rk4')
        assert set(C_new.keys()) == set(C0.keys())


class TestOdeIntegrateButcher5:
    """Tests for Butcher 5th order ODE integration."""

    def test_exponential_decay(self, simple_ode_system):
        """Butcher5 should accurately integrate exponential decay."""
        C0 = dict(simple_ode_system['C0'])
        coef = simple_ode_system['coef']
        rates = simple_ode_system['rates']
        dcdt = simple_ode_system['dcdt']
        dt = simple_ode_system['dt']
        T = simple_ode_system['T']

        time = np.linspace(0, T, int(T / dt) + 1)
        num_sol = np.array([C0['C']])

        for i in range(1, len(time)):
            C_new, _, _ = ode_integrate(C0, dcdt, rates, coef, dt, solver='butcher5')
            C0['C'] = C_new['C']
            num_sol = np.append(num_sol, C_new['C'])

        analytical = 1.0 * np.exp(-coef['k'] * time)
        assert_allclose(num_sol, analytical, rtol=1e-4)

    def test_butcher5_returns_three_values(self, simple_ode_system):
        """Butcher5 should return C_new, rates_per_element, and rates_per_rate."""
        C0 = simple_ode_system['C0']
        coef = simple_ode_system['coef']
        rates = simple_ode_system['rates']
        dcdt = simple_ode_system['dcdt']
        dt = simple_ode_system['dt']

        result = ode_integrate(C0, dcdt, rates, coef, dt, solver='butcher5')
        assert len(result) == 3
        C_new, rates_per_element, rates_per_rate = result
        assert 'C' in C_new
        assert 'C' in rates_per_element
        assert 'R' in rates_per_rate

    def test_butcher5_rates_per_rate(self, simple_ode_system):
        """Butcher5 rates_per_rate should contain arrays for all rate names."""
        C0 = simple_ode_system['C0']
        coef = simple_ode_system['coef']
        rates = simple_ode_system['rates']
        dcdt = simple_ode_system['dcdt']
        dt = simple_ode_system['dt']

        _, _, rates_per_rate = ode_integrate(C0, dcdt, rates, coef, dt, solver='butcher5')
        assert set(rates_per_rate.keys()) == set(rates.keys())
        for rate_name in rates_per_rate:
            assert isinstance(rates_per_rate[rate_name], (float, np.floating, np.ndarray))

    def test_butcher5_matches_rk4(self, simple_ode_system):
        """Butcher5 and RK4 should produce similar results for simple decay."""
        C0_b = dict(simple_ode_system['C0'])
        C0_r = dict(simple_ode_system['C0'])
        coef = simple_ode_system['coef']
        rates = simple_ode_system['rates']
        dcdt = simple_ode_system['dcdt']
        dt = simple_ode_system['dt']

        C_b, _, _ = ode_integrate(C0_b, dcdt, rates, coef, dt, solver='butcher5')
        C_r, _, _ = ode_integrate(C0_r, dcdt, rates, coef, dt, solver='rk4')
        assert_allclose(C_b['C'], C_r['C'], rtol=1e-3)


class TestOdeIntegrateMultiSpecies:
    """Tests for ODE integration with multiple species."""

    def test_two_species_decay(self):
        """Test decay of two independent species."""
        C0 = {'A': 1.0, 'B': 2.0}
        coef = {'k1': 1.0, 'k2': 2.0}
        rates = {'R1': 'k1*A', 'R2': 'k2*B'}
        dcdt = {'A': '-R1', 'B': '-R2'}
        dt = 0.0001
        T = 0.01

        time = np.linspace(0, T, int(T / dt) + 1)
        A_sol = [C0['A']]
        B_sol = [C0['B']]

        for i in range(1, len(time)):
            C_new, _, _ = ode_integrate(C0, dcdt, rates, coef, dt, solver='rk4')
            C0 = C_new
            A_sol.append(C_new['A'])
            B_sol.append(C_new['B'])

        # Compare to analytical
        A_analytical = 1.0 * np.exp(-1.0 * time)
        B_analytical = 2.0 * np.exp(-2.0 * time)
        assert_allclose(A_sol, A_analytical, rtol=1e-4)
        assert_allclose(B_sol, B_analytical, rtol=1e-4)

    def test_coupled_species(self):
        """Test coupled reaction A -> B."""
        C0 = {'A': 1.0, 'B': 0.0}
        coef = {'k': 1.0}
        rates = {'R': 'k*A'}
        dcdt = {'A': '-R', 'B': 'R'}
        dt = 0.0001
        T = 0.01

        for i in range(int(T / dt)):
            C_new, _, _ = ode_integrate(C0, dcdt, rates, coef, dt, solver='rk4')
            C0 = C_new

        # Mass conservation: A + B should stay constant
        assert_allclose(C_new['A'] + C_new['B'], 1.0, rtol=1e-10)


class TestOdeIntegrateKeyError:
    """Tests for error handling in ODE integration."""

    def test_mismatched_keys_raises_error(self):
        """Mismatched keys in dcdt and C0 should raise KeyError."""
        C0 = {'C': 1}
        coef = {'k': 2}
        rates = {'R': 'k*C'}
        dcdt = {'WRONG_KEY': '-R'}  # Wrong key
        dt = 0.0001

        with pytest.raises(KeyError):
            ode_integrate(C0, dcdt, rates, coef, dt, solver='rk4')

    def test_unknown_solver_raises_error(self):
        """Unknown solver name should raise ValueError."""
        C0 = {'C': 1.0}
        coef = {'k': 2}
        rates = {'R': 'k*C'}
        dcdt = {'C': '-R'}
        dt = 0.0001

        with pytest.raises(ValueError, match="Unknown solver"):
            ode_integrate(C0, dcdt, rates, coef, dt, solver='implicit')

    def test_invalid_solver_name_raises_error(self):
        """Completely invalid solver name should raise ValueError."""
        C0 = {'C': 1.0}
        coef = {'k': 2}
        rates = {'R': 'k*C'}
        dcdt = {'C': '-R'}
        dt = 0.0001

        with pytest.raises(ValueError, match="Unknown solver"):
            ode_integrate(C0, dcdt, rates, coef, dt, solver='nonexistent')


class TestCreateOdeFunction:
    """Tests for ODE function string generation."""

    def test_function_string_format(self):
        """Generated function string should be valid Python."""
        species = {'A': None, 'B': None}
        functions = {}
        constants = {'k': 1.0}
        rates = {'R': 'k*A'}
        dcdt = {'A': '-R', 'B': 'R'}

        func_str = create_ode_function(species, functions, constants, rates, dcdt)
        assert 'def f(t, y):' in func_str
        assert 'return dydt' in func_str

    def test_function_includes_species(self):
        """Generated function should include species extraction."""
        species = {'A': None, 'B': None}
        functions = {}
        constants = {'k': 1.0}
        rates = {'R': 'k*A'}
        dcdt = {'A': '-R', 'B': 'R'}

        func_str = create_ode_function(species, functions, constants, rates, dcdt)
        assert 'A = np.clip' in func_str
        assert 'B = np.clip' in func_str

    def test_function_includes_rates(self):
        """Generated function should include rate expressions."""
        species = {'A': None}
        functions = {}
        constants = {'k': 1.0}
        rates = {'R': 'k*A'}
        dcdt = {'A': '-R'}

        func_str = create_ode_function(species, functions, constants, rates, dcdt)
        assert 'R = k*A' in func_str

    def test_non_negative_rates_option(self):
        """non_negative_rates option should add rate clamping."""
        species = {'A': None}
        functions = {}
        constants = {'k': 1.0}
        rates = {'R': 'k*A'}
        dcdt = {'A': '-R'}

        func_str = create_ode_function(
            species, functions, constants, rates, dcdt, non_negative_rates=True)
        assert 'R = R*(R>0)' in func_str

    def test_dcdt_assignment_follows_species_order(self):
        """Generated derivative indexes should not depend on dcdt insertion order."""
        species = {'A': None, 'B': None}
        functions = {'scaled': 'k * A'}
        constants = {'k': 1.0}
        rates = {'R': 'scaled'}
        dcdt = {'B': 'R', 'A': '-R'}

        func_str = create_ode_function(species, functions, constants, rates, dcdt)
        local_vars = {}
        exec(func_str, expression_namespace(), local_vars)
        dydt = local_vars['f'](0, np.array([1.0, 0.0]))

        assert_allclose(dydt, [-1.0, 1.0])

    def test_missing_dcdt_raises_error(self):
        """Every species should have an explicit derivative expression."""
        with pytest.raises(ValueError, match="Missing dcdt"):
            create_ode_function(
                {'A': None, 'B': None},
                {},
                {},
                {},
                {'A': '0'})


class TestCreateRateFunction:
    """Tests for rate function string generation."""

    def test_rate_function_string_format(self):
        """Generated rate function string should be valid Python."""
        species = {'A': None}
        functions = {}
        constants = {'k': 1.0}
        rates = {'R': 'k*A'}
        dcdt = {'A': '-R'}

        func_str = create_rate_function(species, functions, constants, rates, dcdt)
        assert 'def rates(y):' in func_str
        assert 'return' in func_str

    def test_rate_function_returns_rates(self):
        """Generated function should return rate values."""
        species = {'A': None}
        functions = {}
        constants = {'k': 1.0}
        rates = {'R1': 'k*A', 'R2': 'k*A*A'}
        dcdt = {'A': '-R1-R2'}

        func_str = create_rate_function(species, functions, constants, rates, dcdt)
        assert 'return R1,' in func_str or 'return R2,' in func_str


class TestCreateSolver:
    """Tests for scipy ODE solver creation."""

    def test_creates_solver_object(self):
        """create_solver should return a scipy ODE solver."""
        def dydt(t, y):
            return -y
        solver = create_solver(dydt)
        assert solver is not None
        assert hasattr(solver, 'integrate')


class TestOdeIntegrateScipy:
    """Tests for scipy-based ODE integration."""

    def test_exponential_decay(self):
        """Scipy solver should handle exponential decay."""
        def dydt(t, y):
            return -2.0 * y
        solver = create_solver(dydt)
        yinit = np.array([1.0])
        timestep = 1.0

        y_final = ode_integrate_scipy(solver, yinit, timestep)

        assert solver.t == timestep
        assert_allclose(y_final[0], np.exp(-2.0 * timestep), rtol=3e-3)

    def test_failed_lsoda_step_raises(self):
        from scipy.integrate import ode

        solver = ode(lambda t, y: -1000.0 * y).set_integrator('lsoda', nsteps=1)
        with pytest.warns(UserWarning, match="Excess work"), pytest.raises(ODESolverError):
            ode_integrate_scipy(solver, np.array([1.0]), 1.0)

    def test_success_without_reaching_target_raises(self):
        class EarlyReturnSolver:
            def set_initial_value(self, y, t):
                self.y, self.t = y, t

            def integrate(self, target):
                self.t = 0.75 * target

            def successful(self):
                return True

            def get_return_code(self):
                return 2

        solver = EarlyReturnSolver()
        with pytest.raises(ODESolverError, match=r"reach t=1\.0: reached t=0\.75"):
            ode_integrate_scipy(solver, np.array([1.0]), 1.0)


class TestVectorizedODE:
    """Tests for vectorized ODE solver."""

    def test_vectorized_ode_function_generation(self):
        """Test that vectorized ODE function is generated correctly."""
        from porousmedialab.desolver import create_vectorized_ode_function

        species = {'A': {}, 'B': {}}
        functions = {}
        constants = {'k': 1.0}
        rates = {'R': 'k * A'}
        dcdt = {'A': '-R', 'B': 'R'}
        N = 10

        fun_str = create_vectorized_ode_function(
            species, functions, constants, rates, dcdt, N)

        assert 'f_vectorized' in fun_str
        assert 'y.reshape(2, 10)' in fun_str
        assert 'dydt_2d.ravel()' in fun_str

    def test_vectorized_ode_integration(self):
        """Test that vectorized ODE integration works correctly."""
        from porousmedialab.desolver import (
            create_vectorized_ode_function,
            ode_integrate_vectorized
        )

        species = {'A': {}}
        functions = {}
        constants = {'k': 1.0}
        rates = {'R': 'k * A'}
        dcdt = {'A': '-R'}
        N = 5

        fun_str = create_vectorized_ode_function(
            species, functions, constants, rates, dcdt, N)
        local_vars = {'np': np}
        exec(fun_str, {'np': np}, local_vars)
        f = local_vars['f_vectorized']

        # Initial concentrations (all spatial points start at 1.0)
        yinit = np.ones(N)
        timestep = 0.1

        ynew = ode_integrate_vectorized(f, yinit, timestep)

        # After t=0.1 with dy/dt = -A, A should be approximately exp(-0.1)
        expected = np.exp(-0.1)
        assert_allclose(ynew, expected * np.ones(N), rtol=0.01)

    def test_vectorized_matches_sequential(self):
        """Verify vectorized and sequential produce same results."""
        from porousmedialab.column import Column

        # Run vectorized (default scipy)
        col1 = Column(length=5, dx=0.5, tend=0.1, dt=0.01, ode_method='scipy')
        col1.add_species(theta=1, name='A', D=0.1, init_conc=1.0,
                         bc_top_value=1, bc_top_type='dirichlet',
                         bc_bot_value=0, bc_bot_type='flux')
        col1.constants['k'] = 1.0
        col1.rates['R'] = 'k * A'
        col1.dcdt['A'] = '-R'
        col1.solve(verbose=False)
        result_vec = col1.species['A']['concentration'].copy()

        # Run sequential for comparison
        col2 = Column(length=5, dx=0.5, tend=0.1, dt=0.01, ode_method='scipy_sequential')
        col2.add_species(theta=1, name='A', D=0.1, init_conc=1.0,
                         bc_top_value=1, bc_top_type='dirichlet',
                         bc_bot_value=0, bc_bot_type='flux')
        col2.constants['k'] = 1.0
        col2.rates['R'] = 'k * A'
        col2.dcdt['A'] = '-R'
        col2.solve(verbose=False)
        result_seq = col2.species['A']['concentration'].copy()

        # Different solvers (BDF vs lsoda) have slightly different results
        np.testing.assert_allclose(result_vec, result_seq, rtol=1e-3)

    def test_vectorized_multi_species(self):
        """Test vectorized solver with multiple species."""
        from porousmedialab.column import Column

        col = Column(length=5, dx=0.5, tend=0.1, dt=0.01, ode_method='scipy')
        col.add_species(theta=0.9, name='O2', D=1.0, init_conc=1.0,
                        bc_top_value=1, bc_top_type='dirichlet',
                        bc_bot_value=0, bc_bot_type='flux')
        col.add_species(theta=0.9, name='CH4', D=0.5, init_conc=1.0,
                        bc_top_value=0, bc_top_type='flux',
                        bc_bot_value=1, bc_bot_type='dirichlet')
        col.constants['k'] = 0.5
        col.rates['R'] = 'k * O2 * CH4'
        col.dcdt['O2'] = '-R'
        col.dcdt['CH4'] = '-R'

        # Should not raise any errors
        col.solve(verbose=False)

        # Both concentrations should remain positive
        assert np.all(col.species['O2']['concentration'] >= 0)
        assert np.all(col.species['CH4']['concentration'] >= 0)


class TestODESolverError:
    """Tests for ODESolverError exception."""

    def test_ode_solver_error_is_runtime_error(self):
        """ODESolverError should be a subclass of RuntimeError."""
        assert issubclass(ODESolverError, RuntimeError)

    def test_ode_solver_error_can_be_raised(self):
        """ODESolverError should be raiseable with a message."""
        with pytest.raises(ODESolverError, match="test message"):
            raise ODESolverError("test message")


class TestInputValidation:
    """Tests for input validation in create_template_AL_AR."""

    def test_create_template_raises_on_negative_dx(self):
        """Test that dx < 0 raises ValueError."""
        phi = np.ones(10)
        with pytest.raises(ValueError, match="dx must be positive"):
            create_template_AL_AR(
                phi, diff_coef=1e-5, adv_coef=0.1,
                bc_top_type='dirichlet', bc_bot_type='neumann',
                dt=0.1, dx=-1, N=10
            )

    def test_create_template_raises_on_zero_dx(self):
        """Test that dx = 0 raises ValueError."""
        phi = np.ones(10)
        with pytest.raises(ValueError, match="dx must be positive"):
            create_template_AL_AR(
                phi, diff_coef=1e-5, adv_coef=0.1,
                bc_top_type='dirichlet', bc_bot_type='neumann',
                dt=0.1, dx=0, N=10
            )

    def test_create_template_raises_on_zero_porosity(self):
        """Test that phi containing zero raises ValueError."""
        phi = np.array([0.5, 0, 0.5, 0.5, 0.5])
        with pytest.raises(ValueError, match="Porosity.*cannot contain zero"):
            create_template_AL_AR(
                phi, diff_coef=1e-5, adv_coef=0.1,
                bc_top_type='dirichlet', bc_bot_type='neumann',
                dt=0.1, dx=1, N=5
            )

    def test_create_template_raises_on_negative_diffusion(self):
        """Test that negative diffusion coefficient raises ValueError."""
        phi = np.ones(5)
        with pytest.raises(ValueError, match="Diffusion coefficient must be positive"):
            create_template_AL_AR(
                phi, diff_coef=-1e-5, adv_coef=0.1,
                bc_top_type='dirichlet', bc_bot_type='neumann',
                dt=0.1, dx=1, N=5
            )

    def test_create_template_raises_on_zero_diffusion(self):
        """Test that zero diffusion coefficient raises ValueError."""
        phi = np.ones(5)
        with pytest.raises(ValueError, match="Diffusion coefficient must be positive"):
            create_template_AL_AR(
                phi, diff_coef=0, adv_coef=0.1,
                bc_top_type='dirichlet', bc_bot_type='neumann',
                dt=0.1, dx=1, N=5
            )

    @pytest.mark.parametrize('overrides,match', [
        ({'phi': np.array([0.5, -0.1, 0.5, 0.5, 0.5])}, 'zero or negative'),
        ({'phi': np.array([0.5, np.nan, 0.5, 0.5, 0.5])}, 'must be finite'),
        ({'phi': np.array([0.5, np.inf, 0.5, 0.5, 0.5])}, 'must be finite'),
        ({'phi': np.full(4, 0.5)}, 'length N=5'),
        ({'phi': np.full(6, 0.5)}, 'length N=5'),
        ({'phi': 0.5}, 'length N=5'),
        ({'phi': np.full((5, 1), 0.5)}, 'length N=5'),
        ({'phi': np.empty(0), 'N': 0}, 'N must be an integer >= 2'),
        ({'phi': np.full(1, 0.5), 'N': 1}, 'N must be an integer >= 2'),
        ({'N': 5.0}, 'N must be an integer >= 2'),
        ({'diff_coef': np.full(5, 1.0)}, 'must be a scalar'),
        ({'diff_coef': np.nan}, 'positive and finite'),
        ({'diff_coef': np.inf}, 'positive and finite'),
    ], ids=[
        'negative-phi', 'nan-phi', 'infinite-phi', 'short-phi', 'long-phi', 'scalar-phi',
        'column-vector-phi', 'zero-nodes', 'one-node', 'float-N', 'array-D', 'nan-D', 'infinite-D',
    ])
    def test_create_template_rejects_invalid_input(self, overrides, match):
        arguments = dict(phi=np.full(5, 0.5), diff_coef=1.0, adv_coef=0.0,
                         bc_top_type='flux', bc_bot_type='flux', dt=0.01, dx=0.5, N=5)
        arguments.update(overrides)
        with pytest.raises(ValueError, match=match):
            create_template_AL_AR(**arguments)

class TestBoundaryConditionCombinations:
    """Check boundary coupling and RHS values across the three boundary kinds."""

    BC_COMBINATIONS = [
        (top, bot)
        for top in ('dirichlet', 'neumann', 'danckwerts')
        for bot in ('dirichlet', 'neumann', 'danckwerts')
    ]

    @pytest.mark.parametrize("bc_top_type,bc_bot_type", BC_COMBINATIONS)
    def test_create_template_combinations(self, bc_top_type, bc_bot_type):
        """Dirichlet rows decouple from the neighbour. Flux rows stay coupled."""
        phi = np.ones(5)
        AL, AR = create_template_AL_AR(
            phi, diff_coef=1.0, adv_coef=0.0,
            bc_top_type=bc_top_type, bc_bot_type=bc_bot_type,
            dt=0.01, dx=0.1, N=5
        )
        AL_dense = AL.toarray()
        if bc_top_type == 'dirichlet':
            assert AL_dense[0, 1] == 0
        else:
            assert AL_dense[0, 1] != 0
        if bc_bot_type == 'dirichlet':
            assert AL_dense[-1, -2] == 0
        else:
            assert AL_dense[-1, -2] != 0

    @pytest.mark.parametrize("bc_top_type,bc_bot_type", BC_COMBINATIONS)
    def test_update_matrices_combinations(self, bc_top_type, bc_bot_type):
        """Apply prescribed concentrations and fluxes independently at each end."""
        N = 5
        phi = np.ones(N)
        AL, AR = create_template_AL_AR(
            phi, diff_coef=1.0, adv_coef=0.0,
            bc_top_type=bc_top_type, bc_bot_type=bc_bot_type,
            dt=0.01, dx=0.1, N=N
        )
        bc_top, bc_bot = 1.0, 0.5
        profile, B = update_matrices_due_to_bc(
            AR, np.zeros(N), phi, diff_coef=1.0, adv_coef=0.0,
            bc_top_type=bc_top_type, bc_top=bc_top,
            bc_bot_type=bc_bot_type, bc_bot=bc_bot,
            dt=0.01, dx=0.1, N=N
        )
        assert len(B) == N
        expected_profile = np.zeros(N)
        expected_influx = np.zeros(N)
        for kind, node, value in ((bc_top_type, 0, bc_top), (bc_bot_type, -1, bc_bot)):
            if kind == 'dirichlet':
                expected_profile[node] = value
            else:
                expected_influx[node] = 2 * 0.01 / 0.1 * value
        assert_allclose(profile, expected_profile)
        assert_allclose(B - AR.dot(profile), expected_influx)

    @pytest.mark.parametrize("alias,canonical", [
        ('constant', 'dirichlet'),
        ('flux', 'neumann'),
    ])
    def test_update_matrices_alias_equivalence(self, alias, canonical):
        """'constant'/'flux' aliases yield identical update output to their
        canonical 'dirichlet'/'neumann' types."""
        N = 5
        phi = np.ones(N)

        def run(bc_type):
            _, AR = create_template_AL_AR(
                phi, diff_coef=1.0, adv_coef=0.0,
                bc_top_type=bc_type, bc_bot_type=bc_type,
                dt=0.01, dx=0.1, N=N
            )
            return update_matrices_due_to_bc(
                AR, np.linspace(1.0, 0.0, N), phi, diff_coef=1.0, adv_coef=0.0,
                bc_top_type=bc_type, bc_top=1.0,
                bc_bot_type=bc_type, bc_bot=0.0,
                dt=0.01, dx=0.1, N=N
            )

        p_alias, B_alias = run(alias)
        p_canon, B_canon = run(canonical)
        assert_allclose(p_alias, p_canon)
        assert_allclose(B_alias, B_canon)

    def test_update_matrices_invalid_type_raises_top_first(self):
        """Invalid BC types passed to update_matrices_due_to_bc raise
        InvalidBoundaryConditionError, reporting the top boundary first."""
        N = 5
        phi = np.ones(N)
        _, AR = create_template_AL_AR(
            phi, diff_coef=1.0, adv_coef=0.0,
            bc_top_type='dirichlet', bc_bot_type='dirichlet',
            dt=0.01, dx=0.1, N=N
        )
        with pytest.raises(InvalidBoundaryConditionError, match="top boundary"):
            update_matrices_due_to_bc(
                AR, np.zeros(N), phi, diff_coef=1.0, adv_coef=0.0,
                bc_top_type='bogus', bc_top=1.0,
                bc_bot_type='also_bogus', bc_bot=0.0,
                dt=0.01, dx=0.1, N=N
            )


class TestOdeIntegrateRefactor:
    """Regression coverage for the ode_integrate module-level helpers
    (_k_loop/_sum_k/_rk4_step/_butcher5_step), using exact / very tight checks.

    The golden values were regenerated after the Tier-4 fix that removed the
    spurious second ``* dt`` in ``_sum_k`` (which had collapsed both solvers to
    first-order Euler accuracy). They are captured exactly from the corrected
    implementation; the companion convergence-order test
    (test_solver_convergence_order) independently validates that rk4/butcher5
    deliver their nominal high order, so a future reintroduction of the bug
    fails even if someone re-captures a golden."""

    # One-step golden outputs captured from the corrected implementation for
    # C0={'C': 1.0}, k=2.0, R='k*C', dcdt={'C': '-R'}, dt=0.01. rk4 matches the
    # exact e^-0.02 = 0.9801986733067553 to its 4th-order truncation residual
    # (~2.7e-11); butcher5 matches to ~1e-14. The two are now distinct (the old
    # shared value 0.9800019998666734 was an artifact of the Euler-collapse bug).
    GOLDEN_C_NEW = {
        'rk4': 0.9801986733333333,
        'butcher5': 0.9801986733067667,
    }

    @pytest.mark.parametrize("solver", ['rk4', 'butcher5'])
    def test_single_step_golden_value(self, solver):
        """A single integration step reproduces the captured golden value."""
        C_new, _, _ = ode_integrate(
            {'C': 1.0}, {'C': '-R'}, {'R': 'k*C'}, {'k': 2.0}, 0.01, solver=solver)
        assert_allclose(float(C_new['C']), self.GOLDEN_C_NEW[solver],
                        rtol=1e-12, atol=0)

    @pytest.mark.parametrize("solver", ['rk4', 'butcher5'])
    def test_deterministic_vector_input(self, solver):
        """Two identical calls on a multi-species vector input return
        bit-identical results (no hidden state or ordering nondeterminism)."""
        def make_inputs():
            C0 = {'A': np.array([1.0, 0.5, 0.2]),
                  'B': np.array([0.0, 0.1, 0.3])}
            return C0, {'A': '-R1', 'B': 'R1-R2'}, \
                {'R1': 'k1*A', 'R2': 'k2*B'}, {'k1': 1.0, 'k2': 0.5}

        C0a, dcdt, rates, coef = make_inputs()
        C0b, _, _, _ = make_inputs()
        res_a = ode_integrate(C0a, dcdt, rates, coef, 0.01, solver=solver)
        res_b = ode_integrate(C0b, dcdt, rates, coef, 0.01, solver=solver)
        for da, db in zip(res_a, res_b):
            assert set(da.keys()) == set(db.keys())
            for key in da:
                np.testing.assert_array_equal(da[key], db[key])

    @pytest.mark.parametrize("solver", ['rk4', 'butcher5'])
    def test_vector_multispecies_matches_analytical_decay(self, solver):
        """Vectorized multi-point integration of independent decay matches the
        analytical exponential solution at each spatial point (both solvers)."""
        C0 = {'A': np.array([1.0, 2.0, 0.5])}
        coef = {'k': 1.0}
        rates = {'R': 'k*A'}
        dcdt = {'A': '-R'}
        dt, T = 0.0001, 0.01
        steps = int(T / dt)
        init = C0['A'].copy()
        for _ in range(steps):
            C0, _, _ = ode_integrate(C0, dcdt, rates, coef, dt, solver=solver)
        analytical = init * np.exp(-coef['k'] * (steps * dt))
        assert_allclose(C0['A'], analytical, rtol=1e-4)

    @pytest.mark.parametrize("solver,min_order",
                             [('rk4', 3.0), ('butcher5', 4.0)])
    def test_solver_convergence_order(self, solver, min_order):
        """Reference-free guard that rk4/butcher5 deliver their nominal high
        order on dC/dt=-kC. This permanently locks out the first-order Euler
        collapse caused by an erroneous extra ``* dt`` in ``_sum_k``: even if a
        golden above were re-captured from buggy code, the measured order would
        drop to ~1 and fail here.

        The step sizes 0.04/0.02 are chosen to keep both solvers' errors well
        above the float64 roundoff floor (butcher5 reaches ~1e-15 by dt=0.005,
        where rounding noise could perturb the measured order); the thresholds
        (3.0 / 4.0) sit comfortably below the true orders (~4.0 / ~5.1) yet far
        above Euler's 1.0, so the guard is robust across BLAS/numpy builds."""
        k = 2.0
        exact = np.exp(-k)  # integrate from C0=1 over t in [0, 1]

        def final_error(dt):
            C = {'C': np.array([1.0])}
            for _ in range(int(round(1.0 / dt))):
                C, _, _ = ode_integrate(
                    C, {'C': '-R'}, {'R': 'k*C'}, {'k': k}, dt, solver=solver)
            return abs(float(C['C'][0]) - exact)

        measured_order = np.log2(final_error(0.04) / final_error(0.02))
        assert measured_order >= min_order, (
            f"{solver} convergence order {measured_order:.2f} < {min_order} "
            "(possible reintroduction of the _sum_k double-dt Euler bug)")

    # Exact one-step outputs captured from the corrected implementation (Tier-4
    # _sum_k fix) for the nonlinear multi-species vector system below at dt=0.2,
    # where rk4 and butcher5 diverge by ~5e-3 (far above the 1e-12 match
    # tolerance) so the two solvers have DISTINCT goldens. A very tight rtol pins
    # the exact floats while tolerating last-ULP cross-platform noise; a real
    # reorder/drift would be orders of magnitude larger.
    _VEC_GOLDEN = {
        'rk4': {
            'A': [0.7081414362939611, 1.1709248681758635, 0.37450940565395113],
            'B': [0.63698576434565, 0.7141500797468379, 0.9876987081007542],
        },
        'butcher5': {
            'A': [0.7081343485545629, 1.1714497516826388, 0.3745011010849979],
            'B': [0.6368156451852285, 0.7089778108256812, 0.9876764815079293],
        },
    }

    @staticmethod
    def _nonlinear_vector_system():
        """Fresh nonlinear coupled multi-species vector system (3 spatial points)."""
        return (
            {'A': np.array([1.0, 2.0, 0.5]), 'B': np.array([0.5, 0.1, 1.0])},
            {'A': '-R1 - R2', 'B': 'R1 - R2'},
            {'R1': 'k1*A*A', 'R2': 'k2*A*B'},
            {'k1': 1.5, 'k2': 0.8},
        )

    @pytest.mark.parametrize("solver", ['rk4', 'butcher5'])
    def test_vector_golden_matches_reference(self, solver):
        """One step on a nonlinear multi-species vector input reproduces the exact
        per-solver reference output, locking in the post-refactor floats. Because
        the rk4 and butcher5 goldens differ (see next test), this fails if the
        solver dispatch or a stage weight were changed."""
        C0, dcdt, rates, coef = self._nonlinear_vector_system()
        C_new, _, _ = ode_integrate(C0, dcdt, rates, coef, 0.2, solver=solver)
        for species, expected in self._VEC_GOLDEN[solver].items():
            assert_allclose(C_new[species], expected, rtol=1e-12, atol=1e-15)

    def test_rk4_and_butcher5_differ_on_nonlinear_system(self):
        """rk4 and butcher5 produce distinct results on this system, so the golden
        test above is solver-distinguishing (a rk4<->butcher5 dispatch swap fails)."""
        C0r, dcdt, rates, coef = self._nonlinear_vector_system()
        C0b, _, _, _ = self._nonlinear_vector_system()
        rk4_out, _, _ = ode_integrate(C0r, dcdt, rates, coef, 0.2, solver='rk4')
        but_out, _, _ = ode_integrate(C0b, dcdt, rates, coef, 0.2, solver='butcher5')
        max_diff = max(float(np.max(np.abs(rk4_out[k] - but_out[k]))) for k in rk4_out)
        assert max_diff > 1e-9


class TestVectorizedRateFunctionWithoutRates:
    def test_returns_an_empty_rate_array(self):
        source = create_vectorized_rate_function({'A': {}}, {}, {}, {}, N=5)
        namespace = {}
        exec(source, expression_namespace(), namespace)

        assert namespace['rates_vectorized'](np.zeros((1, 5))).shape == (0, 5)


def _spectral_radius(matrix):
    return np.max(np.abs(np.linalg.eigvals(matrix)))


class TestTransportDiagnostics:
    @pytest.mark.parametrize('overrides,match', [
        ({'dx': 0}, 'dx must be positive and finite'),
        ({'dx': np.inf}, 'dx must be positive and finite'),
        ({'diff_coef': 0}, 'Diffusion coefficient must be positive and finite'),
        ({'diff_coef': np.nan}, 'Diffusion coefficient must be positive and finite'),
        ({'phi': 1}, '1-D array'),
        ({'phi': [1, 1, 1]}, 'length N=4'),
        ({'phi': [1, 0, 1, 1]}, 'zero or negative'),
        ({'phi': [1, np.inf, 1, 1]}, 'Porosity .* finite'),
        ({'adv_coef': [0, -4, np.nan, 0]}, 'Advection coefficient must be finite'),
        ({'adv_coef': np.inf}, 'Advection coefficient must be finite'),
        ({'dt': np.nan}, 'dt must be a finite scalar'),
    ])
    def test_public_diagnostics_reject_invalid_physical_inputs(self, overrides, match):
        args = dict(phi=np.ones(4), diff_coef=1, adv_coef=[0, -4, 0, 0],
                    bc_top_type='dirichlet', bc_bot_type='dirichlet', dt=0.01, dx=1)
        with pytest.warns(TransportStabilityWarning, match='face Peclet number'):
            AL, AR = create_template_AL_AR(**args, N=4)
        args.update(overrides)
        with pytest.raises(ValueError, match=match):
            transport_diagnostics(AL, AR, **args)

    def test_public_diagnostics_require_matching_square_matrices(self):
        args = (np.ones(4), 1, 0, 'dirichlet', 'dirichlet', 0.01, 1)
        AL, AR = create_template_AL_AR(*args, 4)
        with pytest.raises(ValueError, match='matching square shapes'):
            transport_diagnostics(AL, AR[:-1, :-1], *args)
        with pytest.raises(ValueError, match='matching square shapes'):
            transport_diagnostics(AL[:, :-1], AR[:, :-1], *args)

    def test_assembly_rejects_nan_before_it_can_mask_a_supercritical_face(self):
        with pytest.raises(ValueError, match='Advection coefficient must be finite'):
            create_template_AL_AR(np.ones(4), 1, [0, -4, np.nan, 0],
                                  'dirichlet', 'dirichlet', 0.01, 1, 4)

    def test_opposing_inflows_lose_implicit_positivity_below_peclet_threshold(self):
        args = (np.ones(2), 1, [1, -1], 'flux', 'flux', 2, 1)
        with pytest.warns(TransportStabilityWarning, match='loses implicit positivity'):
            AL, AR = create_template_AL_AR(*args, 2)
        diagnostics = transport_diagnostics(AL, AR, *args)
        assert diagnostics.peclet == 0
        assert diagnostics.boundary_peclet == (1, 1)
        assert diagnostics.nonpositive_diagonal == ()
        assert np.min(np.linalg.inv(AL.toarray())) < 0
        assert diagnostics.loses_positivity

    def test_boundary_growth_can_preserve_implicit_positivity(self):
        args = (np.array([0.9] + [0.3] * 10), 1, 2, 'flux', 'dirichlet', 0.05, 1)
        with pytest.warns(TransportStabilityWarning, match='has anti-diffusive boundary growth risk'):
            AL, AR = create_template_AL_AR(*args, 11)
        diagnostics = transport_diagnostics(AL, AR, *args)
        assert diagnostics.peclet == pytest.approx(2)
        assert diagnostics.boundary_peclet == pytest.approx((4, 0))
        assert np.min(np.linalg.inv(AL.toarray())) >= 0
        assert _spectral_radius(np.linalg.solve(AL.toarray(), AR.toarray())) > 1
        assert not diagnostics.loses_positivity

    def test_no_warning_for_large_fourier_number_without_advection(self):
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            create_template_AL_AR(np.ones(5), 1.0, 0.0, 'dirichlet', 'neumann', 1.0, 0.1, 5)

    def test_large_courant_and_fourier_are_informational(self):
        args = (np.full(5, 0.8), 1.0, 1.0, 'danckwerts', 'neumann', 3.0, 1.0)
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            matrices = create_template_AL_AR(*args, 5)
        diagnostics = transport_diagnostics(*matrices, *args)
        assert diagnostics.peclet == pytest.approx(1.0)
        assert diagnostics.courant == pytest.approx(3.0)
        assert diagnostics.fourier == pytest.approx(4.5)
        assert not diagnostics.loses_positivity
        assert diagnostics.message() is None

    def test_mixed_sign_advection_uses_directional_face_porosity(self):
        phi = np.array([0.75, 0.25, 0.5])
        args = (phi, 1.0, [2.0, -1.0, 3.0], 'flux', 'neumann', 0.125, 0.5)
        with pytest.warns(TransportStabilityWarning, match=r'face Peclet number .*2\.25'):
            matrices = create_template_AL_AR(*args, 3)
        diagnostics = transport_diagnostics(*matrices, *args)
        assert diagnostics.peclet == pytest.approx(2.25)
        assert diagnostics.courant == pytest.approx(0.75)
        assert diagnostics.fourier == pytest.approx(17 / 24)
        assert diagnostics.boundary_peclet == pytest.approx((2.0, 0.0))
        assert diagnostics.anti_diffusive == ()

    def test_layered_porosity_warns_even_when_cell_peclet_is_small(self):
        phi = np.repeat([0.9, 0.1], 5)
        args = (phi, 1.0, -1.0, 'dirichlet', 'dirichlet', 0.1, 0.5)
        with pytest.warns(TransportStabilityWarning, match=r'face Peclet number .*2\.5'):
            matrices = create_template_AL_AR(*args, phi.size)
        assert transport_diagnostics(*matrices, *args).peclet == pytest.approx(2.5)

    @pytest.mark.parametrize('top,bottom,ends', [
        ('flux', 'neumann', ('top',)),
        ('danckwerts', 'danckwerts', ('bottom',)),
        ('danckwerts', 'neumann', ()),
        ('flux', 'danckwerts', ('top', 'bottom')),
        ('dirichlet', 'dirichlet', ()),
    ])
    def test_two_node_grid_checks_only_active_boundary_rows(self, top, bottom, ends):
        args = (np.ones(2), 1.0, 5.0, top, bottom, 0.1, 1.0)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            matrices = create_template_AL_AR(*args, 2)
        diagnostics = transport_diagnostics(*matrices, *args)
        assert diagnostics.anti_diffusive == ends
        if top == 'dirichlet':
            assert diagnostics.peclet == 0.0
            assert caught == []
        else:
            assert diagnostics.peclet == 5.0
            assert len(caught) == 1
            assert caught[0].category is TransportStabilityWarning

    def test_exact_peclet_threshold_never_warns(self):
        pairs = (('dirichlet', 'dirichlet'), ('flux', 'dirichlet'),
                 ('danckwerts', 'danckwerts'), ('dirichlet', 'flux'), ('flux', 'danckwerts'))
        cases = product((0.1, 0.37, 0.5, 0.9, 1.0), (0.05, 0.1, 0.3, 0.5, 1.0, 2.0),
                        (0.7, 1.0, 1e-3, 3.3), (1, -1), pairs)
        with warnings.catch_warnings():
            warnings.simplefilter('error', TransportStabilityWarning)
            # At cancellation, CSR assembly can insert a boundary entry.
            warnings.simplefilter('ignore', SparseEfficiencyWarning)
            for theta, dx, diffusion, direction, (top, bottom) in cases:
                w = direction * 2 * diffusion / dx
                dt = dx * dx / diffusion
                create_template_AL_AR(np.full(9, theta), diffusion, w, top, bottom, dt, dx, 9)

    @pytest.mark.parametrize('theta', [0.1, 0.37, 0.9])
    def test_above_threshold_warns_independently_of_uniform_porosity(self, theta):
        with pytest.warns(TransportStabilityWarning, match=r'Peclet number .* \(> 2\)') as caught:
            create_template_AL_AR(
                np.full(9, theta), 0.7, 2.1 * 0.7 / 0.05, 'dirichlet', 'dirichlet', 0.001, 0.05, 9)
        assert len(caught) == 1
        assert caught[0].filename == __file__

    @pytest.mark.parametrize('n,peclet,top,warning,min_radius,max_radius', [
        (10, 10.0, 'flux', "top 'neumann' inlet", 1.3, np.inf),
        (11, 5.0, 'flux', "top 'neumann' inlet", 1.0 - 1e-9, 1.0 + 1e-9),
        (10, 10.0, 'danckwerts', 'face Peclet', 1.0 - 1e-9, 1.0 + 1e-9),
    ])
    def test_inlet_warning_covers_growth_and_negative_concentrations(
            self, n, peclet, top, warning, min_radius, max_radius):
        with pytest.warns(TransportStabilityWarning, match=warning) as caught:
            AL, AR = create_template_AL_AR(np.ones(n), 1.0, peclet, top, 'dirichlet', 0.5, 1.0, n)
        step = np.linalg.solve(AL.toarray(), AR.toarray())
        assert min_radius < _spectral_radius(step) <= max_radius
        assert step.min() < 0
        if top == 'danckwerts':
            assert 'anti-diffusive' not in str(caught[0].message)

    @pytest.mark.parametrize('top,min_radius', [('danckwerts', 1.01), ('dirichlet', 1.2)])
    def test_closed_outlet_can_amplify_perturbations_in_a_compaction_grid(self, top, min_radius):
        phi = 0.3 + 0.6 * np.exp(-np.linspace(0, 5, 11) / 3)
        w = phi[0] * 40 / phi
        with pytest.warns(TransportStabilityWarning, match="bottom 'danckwerts' outlet"):
            AL, AR = create_template_AL_AR(phi, 1.0, w, top, 'danckwerts', 0.01, 0.5, 11)
        assert _spectral_radius(np.linalg.solve(AL.toarray(), AR.toarray())) > min_radius

    def test_nonpositive_boundary_diagonal_reports_a_time_step_remedy(self):
        args = (np.ones(11), 1.0, 20.0, 'dirichlet', 'danckwerts', 1.0, 1.0)
        with pytest.warns(TransportStabilityWarning, match='non-positive implicit diagonal') as caught:
            AL, AR = create_template_AL_AR(*args, 11)
        assert len(caught) == 1
        assert 'Reduce dt' in str(caught[0].message)
        assert transport_diagnostics(AL, AR, *args).nonpositive_diagonal == ('bottom',)
        assert _spectral_radius(np.linalg.solve(AL.toarray(), AR.toarray())) > 2
