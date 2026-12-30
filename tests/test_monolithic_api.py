"""API, validation, schema, error rollback, and cache tests for coupling='monolithic'."""

import os
import pickle
import subprocess
import sys

import numpy as np
import pytest

import porousmedialab as pml
from porousmedialab import (
    Column,
    Fixed,
    Flux,
    MonolithicSolverError,
    MonolithicSolverStats,
    NegativeConcentrationError,
    NoFlux,
    NumericalInstabilityError,
    StepReport,
    StepState,
    TotalFlux,
    _monolithic,
    reaction_backend,
    stretched_grid,
)
from porousmedialab.richardsmodel import RichardsModel

_HAS_NUMBA = reaction_backend.available()
_BACKENDS = ['numpy', 'compiled'] if _HAS_NUMBA else ['numpy']


def _simple_column(*, backend='numpy', coupling='monolithic', max_step=None,
                   uniform=False, ph_coupling='operator_split', **kw):
    defaults = dict(
        streaming=True,
        ode_method='batched_stiff',
        reaction_backend=backend,
        ph_coupling=ph_coupling,
        coupling=coupling,
        max_step=max_step,
        rtol=1e-4,
        atol=1e-8,
    )
    defaults.update(kw)
    if uniform:
        col = Column(length=1.0, dx=0.1, tend=0.1, dt=0.01, porosity=0.8, **defaults)
    else:
        x = stretched_grid(1.0, 0.05, 0.2)
        col = Column.from_grid(x, tend=0.1, dt=0.01, porosity=0.8, **defaults)
    col.add_species('A', D=1.0, init_conc=1.0, phase='aqueous', top=Fixed(1.0), bottom=NoFlux())
    col.add_species('B', D=1.0, init_conc=0.0, phase='aqueous', top=NoFlux(), bottom=NoFlux())
    col.constants['k'] = 2.0
    col.add_reaction('decay', 'A -> B', 'k * A')
    return col


def test_public_exports_and_error_pickle():
    assert 'MonolithicSolverError' in pml.__all__
    assert 'MonolithicSolverStats' in pml.__all__
    assert issubclass(MonolithicSolverError, NumericalInstabilityError)
    err = MonolithicSolverError('boom', reason='singular', time=0.25, step_size=1e-3, species='A', node=2)
    restored = pickle.loads(pickle.dumps(err))
    assert restored.reason == 'singular'
    assert restored.time == 0.25
    assert restored.step_size == 1e-3
    assert restored.species == 'A'
    assert restored.node == 2


def test_coupling_property_and_max_step_validation():
    col = _simple_column(max_step=0.005)
    assert col.coupling == 'monolithic'
    assert col.max_step == 0.005
    with pytest.raises(AttributeError):
        col.coupling = 'operator_split'

    col.max_step = None
    assert col.max_step is None
    col.max_step = 0.002
    assert col.max_step == 0.002
    for bad in (0, -1e-3, np.nan, np.inf, True, '0.1'):
        with pytest.raises(ValueError, match='max_step'):
            col.max_step = bad

    with pytest.raises(ValueError, match='coupling'):
        Column(1.0, 0.1, 0.1, 0.01, streaming=True, ode_method='batched_stiff', coupling='invalid')

    split_col = _simple_column(coupling='operator_split')
    assert split_col.coupling == 'operator_split'
    assert split_col.max_step is None
    with pytest.raises(ValueError, match="max_step requires coupling='monolithic'"):
        split_col.max_step = 0.01
    with pytest.raises(ValueError, match="max_step requires coupling='monolithic'"):
        _simple_column(coupling='operator_split', max_step=0.01)


def test_validation_rejections_d4():
    x = stretched_grid(1.0, 0.1, 0.3)
    # 1. streaming=False
    with pytest.raises(ValueError, match='streaming=True'):
        Column.from_grid(x, 0.1, 0.01, streaming=False, ode_method='batched_stiff', coupling='monolithic')

    # 2. ode_method != 'batched_stiff'
    with pytest.raises(ValueError, match="ode_method='batched_stiff'"):
        Column.from_grid(x, 0.1, 0.01, streaming=True, ode_method='scipy', coupling='monolithic')

    col_mut = _simple_column()
    col_mut.ode_method = 'scipy'
    with pytest.raises(ValueError, match="ode_method='batched_stiff'"):
        col_mut.step(0.01)

    # 3. acid-base with ph_coupling != 'implicit'
    col_ab = Column.from_grid(x, 0.1, 0.01, streaming=True, ode_method='batched_stiff',
                              coupling='monolithic', porosity=0.8)
    col_ab.add_species('DIC', D=1.0, init_conc=1.0, phase='aqueous', top=Fixed(1.0), bottom=NoFlux())
    col_ab.add_acid(['H2CO3', 'HCO3', 'CO3'], pKa=[6.3, 10.3], charge=0, total='DIC')
    with pytest.raises(ValueError, match="ph_coupling='implicit'"):
        col_ab.check()
    with pytest.raises(ValueError, match="ph_coupling='implicit'"):
        col_ab.step(0.01)

    # 4. Henry / partition equilibrium
    col_h = _simple_column()
    col_h.add_species('G', theta=0.2, D=10.0, init_conc=0.1, top=Fixed(0.1), bottom=NoFlux())
    col_h.add_partition_equilibrium('A', 'G', 0.5)
    with pytest.raises(ValueError, match='Henry|partition'):
        col_h.check()
    with pytest.raises(ValueError, match='Henry|partition'):
        col_h.step(0.01)

    # 5. Water flow (rejected by set_water_flow on streaming AND by _validate_coupling)
    col_wf = _simple_column(uniform=True)
    col_wf_hist = Column(length=1.0, dx=0.1, tend=0.1, dt=0.01, porosity=0.8)
    z_rm = np.linspace(0.0, 1.0, 11)
    rm = RichardsModel(z_rm, col_wf_hist.time, np.full_like(z_rm, -10.0), psiTop=-10.0, psiBot=-10.0)
    rm.solve()
    flow = rm.to_column(col_wf_hist)
    with pytest.raises(ValueError, match='streaming=False'):
        col_wf.set_water_flow(flow, species='A')
    col_wf.water_flow = flow
    with pytest.raises(ValueError, match='water flow'):
        col_wf.check()
    with pytest.raises(ValueError, match='water flow'):
        col_wf.step(0.01)

    # 6. reaction_threads != 1
    with pytest.raises(ValueError, match='reaction_threads=1'):
        Column.from_grid(x, 0.1, 0.01, streaming=True, ode_method='batched_stiff',
                         reaction_threads=2, coupling='monolithic')
    col_th = _simple_column()
    col_th.reaction_threads = 2
    with pytest.raises(ValueError, match='reaction_threads=1'):
        col_th.step(0.01)

    # 7. Non-constant intra-step boundary (callable and table) and nonlocal exchange c0 (callable and table)
    col_bc = Column.from_grid(x, 0.1, 0.01, streaming=True, ode_method='batched_stiff',
                              coupling='monolithic', porosity=0.8)
    col_bc.add_species('A', D=1.0, init_conc=1.0, phase='aqueous', top=Fixed(lambda t: 1.0 + t), bottom=NoFlux())
    with pytest.raises(ValueError, match='constant boundary'):
        col_bc.check()
    with pytest.raises(ValueError, match='constant boundary'):
        col_bc.step(0.01)

    col_tbl = Column.from_grid(x, 0.1, 0.01, streaming=True, ode_method='batched_stiff',
                               coupling='monolithic', porosity=0.8)
    col_tbl.add_species('A', D=1.0, init_conc=1.0, phase='aqueous',
                        top=Fixed(([0.0, 0.01], [1.0, 2.0])), bottom=NoFlux())
    with pytest.raises(ValueError, match='constant boundary'):
        col_tbl.check()
    with pytest.raises(ValueError, match='constant boundary'):
        col_tbl.step(0.01)

    col_ex_tbl = Column.from_grid(x, 0.1, 0.01, streaming=True, ode_method='batched_stiff',
                                  coupling='monolithic', porosity=0.8)
    col_ex_tbl.add_species('A', D=1.0, init_conc=1.0, phase='aqueous', top=Fixed(1.0), bottom=NoFlux())
    col_ex_tbl.add_nonlocal_exchange('A', 2.0, c0=([0.0, 0.01], [1.0, 2.0]))
    with pytest.raises(ValueError, match='constant nonlocal exchange'):
        col_ex_tbl.check()
    with pytest.raises(ValueError, match='constant nonlocal exchange'):
        col_ex_tbl.step(0.01)

    col_ex = Column.from_grid(x, 0.1, 0.01, streaming=True, ode_method='batched_stiff',
                              coupling='monolithic', porosity=0.8)
    col_ex.add_species('A', D=1.0, init_conc=1.0, phase='aqueous', top=Fixed(1.0), bottom=NoFlux())
    col_ex.add_nonlocal_exchange('A', 2.0, c0=lambda t: 1.0 + t)
    with pytest.raises(ValueError, match='constant nonlocal exchange'):
        col_ex.check()
    with pytest.raises(ValueError, match='constant nonlocal exchange'):
        col_ex.step(0.01)

    # 8. 'raise' species explicit atol > negative_tol
    col_tol = Column.from_grid(x, 0.1, 0.01, streaming=True, ode_method='batched_stiff',
                               coupling='monolithic', negative_policy='raise',
                               negative_tol=1e-9, porosity=0.8)
    col_tol.add_species('A', D=1.0, init_conc=1.0, phase='aqueous', top=Fixed(1.0), bottom=NoFlux(), atol=1e-6)
    with pytest.raises(ValueError, match='exceeds negative_tol'):
        col_tol.check()
    with pytest.raises(ValueError, match='exceeds negative_tol'):
        col_tol.step(0.01)


def test_check_info_note_and_split_defaults():
    col = _simple_column(splitting='strang', time_weight=1.0)
    chk = col.check()
    assert chk.ok
    assert "coupling='monolithic': splitting and time_weight are not used" in str(chk)
    assert any(item.note == "coupling='monolithic': splitting and time_weight are not used"
               for item in chk.items)

    # Split path StepReport retains exact defaults
    split_col = _simple_column(coupling='operator_split')
    rep = split_col.step(0.01)
    assert isinstance(rep, StepReport)
    assert dict(rep.rate_amounts) == {}
    assert rep.monolithic_solver_stats is None
    assert rep.reservoir_top is None
    assert rep.reservoir_delta is None
    assert split_col.monolithic_solver_stats is None


def test_checkpoint_schema_cross_coupling_rejection():
    mono = _simple_column(coupling='monolithic')
    split = _simple_column(coupling='operator_split')
    assert mono._stream_schema()[-1] == 'monolithic'
    assert split._stream_schema()[-1] != 'monolithic'

    mono.step(0.01)
    split.step(0.01)
    s_mono = mono.get_state()
    s_split = split.get_state()
    assert isinstance(s_mono, StepState)
    assert isinstance(s_mono.monolithic_solver_stats, MonolithicSolverStats)
    assert s_split.monolithic_solver_stats is None

    with pytest.raises(ValueError, match='does not match'):
        split.set_state(s_mono)
    with pytest.raises(ValueError, match='does not match'):
        mono.set_state(s_split)

    # max_step is NOT part of checkpoint schema
    mono2 = _simple_column(coupling='monolithic', max_step=0.002)
    mono2.set_state(s_mono)
    assert mono2.step_index == 1


@pytest.mark.parametrize('backend', _BACKENDS)
def test_uniform_and_explicit_grid_with_no_reactions(backend):
    for uniform in (True, False):
        if uniform:
            col = Column(1.0, 0.2, 0.1, 0.01, streaming=True, ode_method='batched_stiff',
                         coupling='monolithic', reaction_backend=backend, porosity=0.8)
        else:
            col = Column.from_grid(stretched_grid(1.0, 0.1, 0.3), 0.1, 0.01, streaming=True,
                                   ode_method='batched_stiff', coupling='monolithic',
                                   reaction_backend=backend, porosity=0.8)
        col.add_species('T', D=1.0, init_conc=0.0, phase='aqueous', top=Fixed(1.0), bottom=NoFlux())
        rep = col.step(0.01)
        assert rep.monolithic_solver_stats.accepted_steps >= 1
        assert rep.monolithic_solver_stats.backend == backend
        assert rep.monolithic_solver_stats.newton_iterations == 0
        assert dict(rep.rate_amounts) == {}
        assert col.mass_balance().species['T'].relative_residual <= 1e-12


@pytest.mark.parametrize('backend', _BACKENDS)
def test_failure_modes_and_rollback_d8(backend):
    def _assert_rollback(col, expected_reason, dt=0.01):
        before = col.get_state()
        before_state = {k: v.copy() for k, v in col.state.items()}
        with pytest.raises(MonolithicSolverError) as exc_info:
            col.step(dt)
        err = exc_info.value
        assert err.reason == expected_reason
        assert err.time is not None
        assert err.step_size is not None
        assert col.step_index == before.step_index
        assert col.current_time == before.current_time
        assert col.monolithic_solver_stats == before.monolithic_solver_stats
        for name, arr in before_state.items():
            np.testing.assert_array_equal(col.state[name], arr)

    # 1. Singular matrix: immobile A=0 (allow negative so no clip) => F=0 => h0=dt => M = 2/dt - k = 0. A shorter step finishes.
    x = np.linspace(0.0, 1.0, 5)
    dt = 0.01
    col_sing = Column.from_grid(x, 0.1, dt, streaming=True, ode_method='batched_stiff',
                                coupling='monolithic', reaction_backend=backend,
                                negative_policy='allow', non_negative_rates=False, porosity=0.8)
    col_sing.add_species('A', theta=1.0, init_conc=0.0, mobile=False, negative_policy='allow')
    col_sing.constants['k'] = 2.0 / dt
    col_sing.dcdt['A'] = 'k * A'
    assert col_sing.step(dt).monolithic_solver_stats.rejected_steps == 1
    np.testing.assert_array_equal(col_sing.state['A'], 0.0)

    # 2. NaN constant (after 1 committed step to verify mid-run rollback too)
    col_nan = _simple_column(backend=backend)
    col_nan.step(0.01)
    col_nan.constants['k'] = np.nan
    _assert_rollback(col_nan, 'nonfinite', 0.01)

    # 3. ode_max_substeps=3 on stiff step
    col_lim = _simple_column(backend=backend, rtol=1e-9, atol=1e-12)
    col_lim.constants['k'] = 1e6
    col_lim.step(1e-7)  # commit one step so rollback checks non-zero step_index
    col_lim.ode_max_substeps = 3
    col_lim.set_boundary('A', top=Fixed(2.0))
    _assert_rollback(col_lim, 'attempt_limit', 1.0)

    # 4. ph_root failure (extreme pKw causing unbracketable charge balance root)
    col_ph = Column.from_grid(x, 0.1, 0.01, streaming=True, ode_method='batched_stiff',
                              coupling='monolithic', ph_coupling='implicit',
                              reaction_backend=backend, negative_policy='allow', porosity=0.8)
    col_ph.add_species('DIC', D=1.0, init_conc=1.0, phase='aqueous', top=Fixed(1.0), bottom=NoFlux())
    col_ph.add_species('Bg', D=1.0, init_conc=0.0, phase='aqueous', top=NoFlux(), bottom=NoFlux())
    col_ph.add_acid(['H2CO3', 'HCO3', 'CO3'], pKa=[6.3, 10.3], charge=0, total='DIC')
    col_ph.add_background_charge('Bg')
    col_ph.constants['k'] = 1e4
    col_ph.dcdt['DIC'] = '-k * HCO3'
    col_ph.step(1e-5)
    # Trigger pH root failure inside step() via extreme pKw (unbracketable charge balance)
    col_ph._acid_base_pKw = 1e300
    _assert_rollback(col_ph, 'ph_root', 0.01)


def test_no_silent_fallback_when_compiled_unavailable(monkeypatch):
    col = _simple_column(backend='compiled')

    def _boom():
        raise reaction_backend._Unavailable('backend_not_installed', 'numba missing')

    monkeypatch.setattr(reaction_backend, '_import_numba', _boom)
    with pytest.raises(RuntimeError, match='backend_not_installed'):
        col.step(0.01)


@pytest.mark.skipif(not _HAS_NUMBA, reason='Numba not installed')
def test_compiled_prepare_and_recompiles_accounting():
    col = _simple_column(backend='compiled')
    reaction_backend.prepare(col)
    r1 = col.step(0.01)
    assert r1.monolithic_solver_stats.recompiles == 0
    col.update_diffusion('A', 2.0)
    col.set_constants(k=5.0)
    col.set_boundary('A', top=Fixed(0.5))
    r2 = col.step(0.01)
    assert r2.monolithic_solver_stats.recompiles == 0
    assert col.monolithic_solver_stats.recompiles == 0
    assert col.monolithic_solver_stats.accepted_steps == (
        r1.monolithic_solver_stats.accepted_steps + r2.monolithic_solver_stats.accepted_steps
    )
    # Positive control: changing a reaction expression must report recompiles >= 1
    col.rates['decay'] = 'k * A * A'
    col.reset()
    r3 = col.step(0.01)
    assert r3.monolithic_solver_stats.recompiles >= 1
    assert col.monolithic_solver_stats.recompiles >= 1


@pytest.mark.skipif(not _HAS_NUMBA, reason='Numba not installed')
def test_compiled_two_process_disk_cache_zero_recompiles(tmp_path):
    cache_dir = tmp_path / 'numba_cache'
    cache_dir.mkdir()
    script = (
        "from porousmedialab import Column, Fixed, NoFlux, reaction_backend, stretched_grid\n"
        "x = stretched_grid(1.0, 0.1, 0.3)\n"
        "col = Column.from_grid(x, 0.1, 0.01, streaming=True, ode_method='batched_stiff',\n"
        "    coupling='monolithic', reaction_backend='compiled', porosity=0.8)\n"
        "col.add_species('A', D=1.0, init_conc=1.0, phase='aqueous', top=Fixed(1.0), bottom=NoFlux())\n"
        "col.add_species('B', D=1.0, init_conc=0.0, phase='aqueous', top=NoFlux(), bottom=NoFlux())\n"
        "col.constants['k'] = 2.0\n"
        "col.add_reaction('decay', 'A -> B', 'k * A')\n"
        "r1 = col.step(0.01)\n"
        "col.update_diffusion('A', 2.0)\n"
        "col.set_constants(k=3.0)\n"
        "col.set_boundary('A', top=Fixed(0.5))\n"
        "r2 = col.step(0.01)\n"
        "print(r1.monolithic_solver_stats.recompiles, r2.monolithic_solver_stats.recompiles)\n"
    )
    env = dict(os.environ, NUMBA_CACHE_DIR=str(cache_dir), OMP_NUM_THREADS='1', NUMBA_NUM_THREADS='1')
    p1 = subprocess.run([sys.executable, '-c', script], env=env, capture_output=True, text=True, check=True)
    p2 = subprocess.run([sys.executable, '-c', script], env=env, capture_output=True, text=True, check=True)
    r1_c1, r2_c1 = map(int, p1.stdout.strip().split())
    r1_c2, r2_c2 = map(int, p2.stdout.strip().split())
    assert r1_c1 >= 1 and r2_c1 == 0
    assert r1_c2 == 0 and r2_c2 == 0


@pytest.mark.skipif(not _HAS_NUMBA, reason='Numba not installed')
def test_compiled_prepare_implicit_ph_pka_pkw_zero_recompiles():
    """Warm compiled prepare() with implicit pH preserves zero recompiles across pKa/pKw updates."""
    x = stretched_grid(1.0, 0.1, 0.3)
    col = Column.from_grid(x, 0.1, 0.01, streaming=True, ode_method='batched_stiff',
                           coupling='monolithic', ph_coupling='implicit',
                           reaction_backend='compiled', porosity=0.8)
    col.add_species('DIC', D=5.0, init_conc=2.0, phase='aqueous', top=Fixed(2.0), bottom=NoFlux())
    col.add_species('Bg', D=5.0, init_conc=0.5, phase='aqueous', top=Fixed(0.5), bottom=NoFlux())
    col.add_acid(['H2CO3', 'HCO3', 'CO3'], pKa=[6.3, 10.3], charge=0, total='DIC')
    col.add_background_charge('Bg')
    col.constants['k'] = 1.0
    col.add_reaction('sink', 'DIC -> ', 'k * H2CO3', per='aqueous')
    reaction_backend.prepare(col)
    r1 = col.step(0.01)
    assert r1.monolithic_solver_stats.recompiles == 0
    ph_before = col.profiles['pH'].copy()
    col.set_constants(k=2.0, pKa={'DIC': [6.0, 10.0]}, pKw=13.7)
    r2 = col.step(0.01)
    assert r2.monolithic_solver_stats.recompiles == 0
    assert col.monolithic_solver_stats.recompiles == 0
    assert float(np.max(np.abs(col.profiles['pH'] - ph_before))) > 0.05


def test_stale_bc_end_cleared_after_callable_boundary_step():
    """Constant callable boundary on step 1 must not break set_boundary() on step 2."""
    col = Column.from_grid(stretched_grid(1.0, 0.1, 0.3), 0.1, 0.01, streaming=True,
                           ode_method='batched_stiff', coupling='monolithic', porosity=0.8)
    col.add_species('A', D=1.0, init_conc=1.0, phase='aqueous', top=Fixed(lambda t: 1.0), bottom=NoFlux())
    col.step(0.01)
    assert '_bc_end' not in col.species['A']
    col.set_boundary('A', top=Fixed(2.0))
    rep2 = col.step(0.01)
    assert col.state['A'][0] == 2.0
    assert rep2.t1 == pytest.approx(0.02)


def test_check_monolithic_ignores_cn_limits_keeps_peclet():
    """check() treats lam=1 under monolithic while retaining spatial Peclet checks."""
    dt = 1.0 / 365.0
    col = Column.from_grid(stretched_grid(10.0, 0.02, 0.5, growth=1.08), 1.0, dt, streaming=True,
                           ode_method='batched_stiff', coupling='monolithic', porosity=0.9)
    col.add_species('O2', D=334.0, init_conc=0.3, phase='aqueous', top=Fixed(0.3), bottom=NoFlux())
    col.add_nonlocal_exchange('O2', 1000.0)
    chk = col.check()
    assert chk.ok
    # Spatial central-advection Peclet check still fires when violated
    col_pe = Column(1.0, 0.2, 0.1, 0.01, streaming=True, ode_method='batched_stiff',
                    coupling='monolithic', advection='central', porosity=0.8)
    col_pe.add_species('A', D=0.01, w=10.0, init_conc=1.0, phase='aqueous', top=Fixed(1.0), bottom=NoFlux())
    pe_chk = col_pe.check()
    assert not pe_chk.ok
    failed = [item for item in pe_chk.items if item.ok is False]
    assert len(failed) == 1
    assert failed[0].species == 'A'
    assert failed[0].quantity == 'peclet'


@pytest.mark.parametrize('backend', _BACKENDS)
def test_in_integrator_nonfinite_retry_and_failure_under_invalid_raise(backend):
    """Spec 4.2 / invalid='raise': stage NaN triggers h*=0.2 retry-to-success and 3-consec nonfinite."""
    # 1. Retry-then-success: Rodas3 stage-3 Y3 overshoots A<0 -> log(A) IEEE invalid -> h*=0.2 recovers
    def _make_decay(expr):
        col = Column.from_grid(np.linspace(0.0, 1.0, 4), 20.0, 10.0, streaming=True,
                               ode_method='batched_stiff', coupling='monolithic',
                               reaction_backend=backend, negative_policy='allow',
                               non_negative_rates=False, rtol=1e-1, atol=1e-2, porosity=1.0)
        col.add_species('A', theta=1.0, init_conc=1.0, mobile=False)
        col.dcdt['A'] = expr
        return col

    base = _make_decay('-1.0 * (A - 0.001)')
    assert base.step(10.0).monolithic_solver_stats.rejected_steps == 0

    col_ok = _make_decay('-1.0 * (A - 0.001) + 1e-12 * log(A)')
    with np.errstate(invalid='raise'):
        rep_ok = col_ok.step(10.0)
    st_ok = rep_ok.monolithic_solver_stats
    assert st_ok.attempts >= 3
    assert st_ok.accepted_steps >= 1
    assert st_ok.rejected_steps >= 1
    assert st_ok.positivity_rejected == 0
    assert col_ok.state['A'].min() > 0.0
    np.testing.assert_allclose(col_ok.state['A'], 0.001, atol=1e-3)

    # 2. Finite at Y0, then 3 consecutive nonfinite trials -> MonolithicSolverError('nonfinite')
    col_nf = Column.from_grid(np.linspace(0.0, 1.0, 4), 1.0, 0.02, streaming=True,
                              ode_method='batched_stiff', coupling='monolithic',
                              reaction_backend=backend, negative_policy='allow',
                              non_negative_rates=False, porosity=1.0)
    col_nf.add_species('A', theta=1.0, init_conc=1.00001, mobile=False)
    col_nf.dcdt['A'] = '-1.0 + 1e-12 * log(A - 0.9999)'
    col_nf.step(1e-5)  # pre-populates workspace and confirms clean stepping before singularity
    state_before = col_nf.state['A'].copy()
    with np.errstate(invalid='raise'), pytest.raises(MonolithicSolverError) as exc_nf:
        col_nf.step(0.02)
    assert exc_nf.value.reason == 'nonfinite'
    assert exc_nf.value.time > 1e-5
    assert col_nf.step_index == 1
    np.testing.assert_allclose(col_nf.state['A'], state_before)
    if backend == 'compiled':
        ws = col_nf.dynamic_functions['monolithic_workspace'][1]
        assert int(ws.counters[3]) >= 3  # attempts
        assert int(ws.counters[1]) >= 3  # rejected_steps


@pytest.mark.parametrize('backend', _BACKENDS)
def test_positivity_underflow_and_boundary_pending_rollback(backend):
    """Spec D-8: positivity stall raises MonolithicSolverError('underflow') with rollback."""
    col_u = Column.from_grid(np.linspace(0.0, 1.0, 5), 1.0, 0.1, streaming=True,
                             ode_method='batched_stiff', coupling='monolithic',
                             reaction_backend=backend, negative_policy='raise',
                             negative_tol=1e-9, non_negative_rates=False, porosity=0.8)
    col_u.add_species('A', D=1.0, init_conc=0.01, phase='aqueous', top=Fixed(0.01), bottom=NoFlux())
    col_u.dcdt['A'] = '-10.0'
    col_u.step(0.0002)
    col_u.set_boundary('A', top=Fixed(0.02))
    state_before = col_u.state['A'].copy()
    pending_before = list(col_u.species['A']['_boundary_pending'])
    with pytest.raises(MonolithicSolverError) as exc_u:
        col_u.step(0.1)
    assert exc_u.value.reason == 'underflow'
    assert exc_u.value.species == 'A'
    assert exc_u.value.node is not None
    assert list(col_u.species['A']['_boundary_pending']) == pending_before
    assert col_u.step_index == 1
    np.testing.assert_allclose(col_u.state['A'], state_before)


@pytest.mark.parametrize('backend', _BACKENDS)
@pytest.mark.parametrize('side', ['top', 'bottom'])
def test_cold_step_negative_dirichlet_boundary_rejected(backend, side):
    """Cold monolithic step 1 rejects negative Dirichlet boundaries under negative_policy='raise'."""
    col = Column(1.0, 0.2, 0.1, 0.01, streaming=True, ode_method='batched_stiff',
                 coupling='monolithic', reaction_backend=backend,
                 negative_policy='raise', porosity=0.8)
    top = Fixed(-0.1) if side == 'top' else NoFlux()
    bottom = Fixed(-0.1) if side == 'bottom' else NoFlux()
    col.add_species('A', D=1.0, init_conc=0.5, phase='aqueous', top=top, bottom=bottom)
    state_before = col.state['A'].copy()
    with pytest.raises(NegativeConcentrationError) as exc_info:
        col.step(0.01)
    assert exc_info.value.species == 'A'
    assert exc_info.value.node == (0 if side == 'top' else col.N - 1)
    assert col.step_index == 0
    np.testing.assert_array_equal(col.state['A'], state_before)


@pytest.mark.parametrize('backend', _BACKENDS)
def test_negative_policy_raise_zero_tol_contract(backend):
    """negative_tol=0.0 disables in-step guard stall while strictly raising on negative commits."""
    # 1. At dt=0.01, transient Rodas3 undershoots do not stall and the committed profile stays > 0
    col_ok = Column(1.0, 0.1, 0.1, 0.01, streaming=True, ode_method='batched_stiff',
                    coupling='monolithic', reaction_backend=backend,
                    negative_policy='raise', negative_tol=0.0, porosity=1.0)
    col_ok.add_species('A', D=1.0, init_conc=0.0, phase='aqueous', top=Fixed(1.0), bottom=NoFlux())
    rep = col_ok.step(0.01)
    assert col_ok.state['A'].min() > 0.0
    assert rep.monolithic_solver_stats.positivity_rejected == 0

    # 2. At dt=1e-3, Rodas3's non-positivity-preserving truncation tail commits < 0 -> raises strictly
    col_tail = Column(1.0, 0.1, 0.1, 1e-3, streaming=True, ode_method='batched_stiff',
                      coupling='monolithic', reaction_backend=backend,
                      negative_policy='raise', negative_tol=0.0, porosity=1.0)
    col_tail.add_species('A', D=1.0, init_conc=0.0, phase='aqueous', top=Fixed(1.0), bottom=NoFlux())
    tail_before = col_tail.state['A'].copy()
    with pytest.raises(NegativeConcentrationError) as exc_tail:
        col_tail.step(1e-3)
    assert exc_tail.value.species == 'A'
    assert exc_tail.value.stage == 'monolithic'
    assert exc_tail.value.time_index == 1
    assert exc_tail.value.tolerance == 0.0
    assert exc_tail.value.entries >= 1
    assert '(x =' in str(exc_tail.value)
    assert col_tail.step_index == 0
    np.testing.assert_array_equal(col_tail.state['A'], tail_before)

    # 3. Multi-species negative crossing reports worst node, total entries, and rolls back cleanly
    col_neg = Column.from_grid(np.linspace(0.0, 1.0, 4), 1.0, 0.01, streaming=True,
                               ode_method='batched_stiff', coupling='monolithic',
                               reaction_backend=backend, negative_policy='raise',
                               negative_tol=0.0, non_negative_rates=False, porosity=0.8)
    col_neg.add_species('A', theta=1.0, init_conc=np.array([0.05, 0.02, 0.05, 0.05]), mobile=False)
    col_neg.add_species('B', theta=1.0, init_conc=np.array([0.05, 0.05, 0.005, 0.05]), mobile=False)
    col_neg.dcdt['A'] = '-10.0'
    col_neg.dcdt['B'] = '-10.0'
    with pytest.raises(NegativeConcentrationError) as exc_neg:
        col_neg.step(0.01)
    assert exc_neg.value.species == 'B'
    assert exc_neg.value.node == 2
    assert exc_neg.value.stage == 'monolithic'
    assert exc_neg.value.time_index == 1
    assert exc_neg.value.entries == 8
    assert exc_neg.value.tolerance == 0.0
    assert col_neg.step_index == 0
    np.testing.assert_allclose(col_neg.state['B'][2], 0.005)


def test_monolithic_boundary_schedule_matches_operator_split():
    """Piecewise-constant boundary schedule resolves per step identically to operator_split."""
    schedule = [(0.0, 'dirichlet', 1.0), (0.015, 'dirichlet', 2.0)]
    col_sp = Column(1.0, 0.1, 0.02, 0.01, streaming=True, ode_method='batched_stiff',
                    coupling='operator_split', porosity=1.0)
    col_mn = Column(1.0, 0.1, 0.02, 0.01, streaming=True, ode_method='batched_stiff',
                    coupling='monolithic', porosity=1.0)
    col_ref = Column(1.0, 0.1, 0.02, 0.01, streaming=True, ode_method='batched_stiff',
                     coupling='monolithic', porosity=1.0)
    for col in (col_sp, col_mn, col_ref):
        col.add_species('A', D=1.0, init_conc=0.5, phase='aqueous', top=Fixed(1.0), bottom=NoFlux())
    col_sp.set_boundary('A', top=schedule)
    col_mn.set_boundary('A', top=schedule)
    assert col_mn.check().ok
    for expected in (1.0, 2.0):
        col_ref.set_boundary('A', top=Fixed(expected))
        col_sp.step(0.01)
        col_mn.step(0.01)
        col_ref.step(0.01)
        assert col_mn.species['A']['bc_top_value'] == col_sp.species['A']['bc_top_value'] == expected
        np.testing.assert_array_equal(col_mn.state['A'], col_ref.state['A'])


def test_edge_cases_zero_species_solid_rate_scc_eq_and_workspace_reuse():
    """Zero-species step, unreferenced per='solid' rate error, SCCPlan identity eq, and banded reuse."""
    # Zero-species column step succeeds cleanly
    col0 = Column(1.0, 0.2, 0.1, 0.01, streaming=True, ode_method='batched_stiff', coupling='monolithic')
    r0 = col0.step(0.01)
    assert r0.t1 == pytest.approx(0.01)
    assert dict(r0.inventory_end) == {}
    assert dict(r0.rate_amounts) == {}

    # Unreferenced add_rate(..., per='solid') without solid species raises clean ValueError (not KeyError)
    col_r = Column(1.0, 0.2, 0.1, 0.01, streaming=True, ode_method='batched_stiff',
                   coupling='monolithic', porosity=0.8)
    col_r.add_species('A', D=1.0, init_conc=1.0, phase='aqueous', top=Fixed(1.0), bottom=NoFlux())
    col_r.add_rate('unused_solid', '1.0', per='solid')
    with pytest.raises(ValueError, match="no species has phase='solid'"):
        col_r.step(0.01)

    # SCCPlan eq=False avoids NumPy array equality crash
    plan1 = _monolithic.build_scc_plan(np.array([0, 1]), [(0, 1), (1, 0)])
    plan2 = _monolithic.build_scc_plan(np.array([0, 1]), [(0, 1), (1, 0)])
    assert plan1 == plan1
    assert plan1 != plan2

    # BandedLinearSolver workspace is reused across steps on NumPy backend
    col_np = _simple_column(backend='numpy')
    col_np.step(0.01)
    solver1 = col_np.dynamic_functions['monolithic_banded_solver'][1]
    col_np.update_diffusion('A', 2.0)
    col_np.step(0.01)
    solver2 = col_np.dynamic_functions['monolithic_banded_solver'][1]
    assert solver1 is solver2


def test_pre_429_pickled_step_state_compat():
    """Section 7: a pre-4.29 StepState pickled without monolithic_solver_stats restores cleanly."""
    col = _simple_column(coupling='operator_split')
    col.step(0.01)
    st = col.get_state()
    legacy = StepState.__new__(StepState)
    legacy.__dict__.update({k: v for k, v in st.__dict__.items() if k != 'monolithic_solver_stats'})
    restored = pickle.loads(pickle.dumps(legacy))
    assert getattr(restored, 'monolithic_solver_stats', None) is None
    col2 = _simple_column(coupling='operator_split')
    col2.set_state(restored)
    assert col2.step_index == 1
    assert col2.step(0.01).t1 == pytest.approx(0.02)


@pytest.mark.skipif(not _HAS_NUMBA, reason='Numba not installed')
def test_monolithic_compile_failure_memoized(monkeypatch):
    """Monolithic compile failures are normalized and memoized in _FAILED_BUILDS."""
    col = _simple_column(backend='compiled')
    col.rates['decay'] = 'k * A * 1.1234567'
    calls = []

    def _fail_build(*args, **kwargs):
        calls.append(1)
        raise RuntimeError('synthetic numba compile error')

    monkeypatch.setattr(reaction_backend, '_build_monolithic_dispatcher', _fail_build)
    monkeypatch.setattr(reaction_backend, '_MONO_CACHE', reaction_backend.OrderedDict())
    monkeypatch.setattr(reaction_backend, '_FAILED_BUILDS', reaction_backend.OrderedDict())
    with pytest.raises(RuntimeError, match='backend_compile_failed'):
        col.step(0.01)
    with pytest.raises(RuntimeError, match='backend_compile_failed'):
        col.step(0.01)
    assert len(calls) == 1
