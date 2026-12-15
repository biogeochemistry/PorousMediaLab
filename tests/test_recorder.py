"""Public contracts for porousmedialab.Recorder (streaming snapshots and ledgers)."""

from importlib.util import find_spec
import pickle
import pickletools
import re
import subprocess
import sys
from types import MappingProxyType

import numpy as np
import pytest

from porousmedialab import Batch, Column, Fixed, Flux, NoFlux, Recorder, Reservoir
from porousmedialab.lab import Lab


H = 1 / 128
COLUMN_UNITS = dict(length='cm', time='yr', concentration='mmol/L')
BATCH_UNITS = dict(time='d', concentration='umol/L')
HAS_XARRAY = find_spec('xarray') is not None
HAS_H5NETCDF = find_spec('h5netcdf') is not None


def assert_bitwise(actual, expected):
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert actual.tobytes() == expected.tobytes()


def make_column(*, streaming=True, method='rk4', splitting='lie', steps=6, width=H,
                units=None, porosity=0.8):
    col = Column(1.0, 0.125, width * steps, width, w=0.01, ode_method=method,
                 splitting=splitting, streaming=streaming, units=units, porosity=porosity)
    col.add_species('A', D=0.02, init_conc=2.0 - col.x, top=Fixed(2.0), bottom=Flux(-0.01))
    col.add_species('B', D=0.01, init_conc=0.5, top=Fixed(0.5), bottom=NoFlux())
    col.constants['k'] = 0.05
    col.rates['R'] = 'k*A'
    col.dcdt.update(A='-R', B='R')
    return col


def make_batch(*, streaming=True, method='rk4', N=1, steps=6, width=0.1, units=None):
    batch = Batch(width * steps, width, ode_method=method, N=N, streaming=streaming, units=units)
    batch.add_species('A', 1.0 if N == 1 else np.linspace(1.0, 2.0, N))
    batch.add_species('B', 0.2)
    batch.constants['k'] = 0.5
    batch.rates['R'] = 'k*A'
    batch.dcdt.update(A='-R', B='R')
    return batch


def make_carbonate(streaming, method='rk4', kind='strang'):
    from tests.test_streaming_step import carbonate
    return carbonate(streaming, method, kind)


def make_reservoir_column(*, source_o2=0.05, H_o2=5.0, conc_o2=0.3, dt=0.02):
    col = Column(
        1.0, 0.2, 0.2, dt,
        streaming=True,
        ode_method='batched_stiff',
        coupling='monolithic',
        reaction_backend='numpy',
        porosity=0.8,
        rtol=1e-7,
        atol=1e-11,
        units=COLUMN_UNITS,
    )
    col.add_species(
        'O2', D=1.0, init_conc=0.2,
        top=Reservoir(height=H_o2, conc=conc_o2, source=source_o2),
        bottom=NoFlux(),
    )
    col.add_species('OM', D=1e-6, init_conc=1.0, top=NoFlux(), bottom=NoFlux())
    col.constants['k'] = 0.2
    col.rates['R_ox'] = 'k*OM*O2'
    col.dcdt.update(O2='-R_ox', OM='-R_ox')
    return col


# R1: History parity (Column lie/strang, Batch N=1/N=3, carbonate diagnostics, M1/M5/M6)
@pytest.mark.parametrize('kind', ['lie', 'strang', 'batch1', 'batch3'])
def test_r1_history_parity_non_acid_base(kind):
    steps = 5
    if kind in ('lie', 'strang'):
        history = make_column(streaming=False, splitting=kind, steps=steps, units=COLUMN_UNITS)
        stream = make_column(streaming=True, splitting=kind, steps=steps, units=COLUMN_UNITS)
        width = H
    else:
        cells = 1 if kind == 'batch1' else 3
        history = make_batch(streaming=False, N=cells, steps=steps, units=BATCH_UNITS)
        stream = make_batch(streaming=True, N=cells, steps=steps, units=BATCH_UNITS)
        width = 0.1

    history.solve(verbose=False)
    rec = Recorder(stream)
    for _ in range(steps):
        report = stream.step(width)
        assert rec.append(report) is report

    np.testing.assert_allclose(rec.time, history.time, rtol=1e-12, atol=0)
    assert list(rec.step_index) == list(range(steps + 1))
    assert rec.species == tuple(n for n in history.species if n != 'TIME')

    for name in rec.species:
        assert_bitwise(rec.concentration(name), history.species[name]['concentration'])
        assert_bitwise(rec.concentration(name)[:, -1], stream.profiles[name])

    if HAS_XARRAY:
        import xarray as xr
        raw_ds = rec.to_xarray()
        rec_ds = raw_ds.assign_coords(time=history.time)
        rec_ds.time.attrs.update(raw_ds.time.attrs)
        hist_ds = history.to_xarray()[list(rec.species)]
        xr.testing.assert_identical(rec_ds, hist_ds)


@pytest.mark.parametrize('kind', ['strang', 3])
def test_r1_and_r8_carbonate_diagnostics_and_t0_nan(kind):
    history = make_carbonate(False, method='rk4', kind=kind)
    stream = make_carbonate(True, method='rk4', kind=kind)
    history.solve(verbose=False)

    rec = Recorder(stream)
    # Before first append, pH is not in model.species yet; diagnostics are NaN at k=0 (M6)
    assert 'HCO3' in rec.species and 'CO3' in rec.species
    assert np.all(np.isnan(rec.concentration('HCO3')[:, 0]))
    assert np.all(np.isnan(rec.concentration('CO3')[:, 0]))

    for _ in range(6):
        rec.append(stream.step(H))

    assert 'pH' in rec.species
    assert 'HCO3' in rec.species and 'CO3' in rec.species
    np.testing.assert_allclose(rec.time, history.time, rtol=1e-12, atol=0)

    # k == 0: pH and diagnostics hold NaN (M6); k >= 1: bitwise equal to history (M1)
    assert np.all(np.isnan(rec.concentration('pH')[:, 0]))
    assert_bitwise(rec.concentration('pH')[:, 1:], history.species['pH']['concentration'][:, 1:])
    for diag in history.diagnostics:
        assert np.all(np.isnan(rec.concentration(diag)[:, 0]))
        assert_bitwise(rec.concentration(diag)[:, 1:], history.diagnostics[diag]['concentration'][:, 1:])

    for name in stream._physical_species():
        assert_bitwise(rec.concentration(name)[:, 1:], history.species[name]['concentration'][:, 1:])
        assert_bitwise(rec.concentration(name)[:, -1], stream.profiles[name])

    if HAS_XARRAY:
        ds = rec.to_xarray()
        assert ds['HCO3'].attrs['kind'] == 'diagnostic'
        assert ds['CO3'].attrs['kind'] == 'diagnostic'
        assert ds['pH'].attrs == {'kind': 'species'}

    df_all = rec.to_dataframe(['DIC', 'HCO3'], include='all', units=True)
    assert list(df_all.columns)[-3:] == ['kind', 'value', 'unit']
    assert set(df_all.loc[df_all['species'] == 'DIC', 'kind']) == {'species'}
    assert set(df_all.loc[df_all['species'] == 'HCO3', 'kind']) == {'diagnostic'}


def test_r1_legacy_acid_base_t0_difference_equals_step1_acid_base_amounts():
    history = Batch(0.2, 0.1, ode_method='rk4', streaming=False)
    stream = Batch(0.2, 0.1, ode_method='rk4', streaming=True)
    for m in (history, stream):
        m.add_species('HAc', 1.0)
        m.add_species('Ac', 1.0)
        m.add_acid(['HAc', 'Ac'], pKa=[4.76], charge=0)
        m.add_species('Na', 0.5)
        m.add_ion('Na', 1)

    history.solve(verbose=False)
    rec = Recorder(stream)
    r1 = stream.step(0.1)
    rec.append(r1)
    rec.append(stream.step(0.1))

    for name in ('HAc', 'Ac'):
        diff = history.species[name]['concentration'][:, 0] - rec.concentration(name)[:, 0]
        np.testing.assert_allclose(diff, r1.acid_base_amounts[name], rtol=1e-13, atol=1e-15)
        assert_bitwise(rec.concentration(name)[:, 1:], history.species[name]['concentration'][:, 1:])


# M5: Constructing Recorder after set_state(mapping) on a started model reads slot [:, -1]
def test_r1_m5_snapshot_reads_live_slot_after_set_state_mapping():
    col = make_column(streaming=True)
    col.step(H)
    imported = {name: col.profiles[name] + 0.75 for name in col._physical_species()}
    col.set_state(imported)
    # After set_state(mapping) on a started model, slot 0 != slot 1
    assert not np.array_equal(col.species['A']['concentration'][:, 0], col.species['A']['concentration'][:, -1])
    rec = Recorder(col)
    assert_bitwise(rec.concentration('A')[:, 0], col.species['A']['concentration'][:, -1])
    assert_bitwise(rec.concentration('A')[:, 0], imported['A'])


# R2: every stride + ledger completeness (M2)
def test_r2_every_stride_and_keep_reports_bitwise_ledger():
    steps = 7
    history = make_column(streaming=False, steps=steps)
    stream = make_column(streaming=True, steps=steps)
    history.solve(verbose=False)

    rec = Recorder(stream, every=3, keep_reports=True)
    assert rec.every == 3
    assert rec.keep_reports is True
    for _ in range(steps):
        rec.append(stream.step(H))

    assert list(rec.step_index) == [0, 3, 6]
    assert list(rec.ledger('step_index')) == list(range(1, steps + 1))
    assert_bitwise(rec.concentration('A'), history.species['A']['concentration'][:, [0, 3, 6]])
    assert len(rec.reports) == steps

    for k, rep in enumerate(rec.reports):
        assert rec.ledger('t0')[k] == rep.t0
        assert rec.ledger('t1')[k] == rep.t1
        assert rec.ledger('dt')[k] == rep.dt
        assert rec.ledger('clamp_count')[k] == float(rep.clamp_count)
        for name in ('A', 'B'):
            assert rec.ledger('inventory_start', name)[k] == rep.inventory_start[name]
            assert rec.ledger('inventory_end', name)[k] == rep.inventory_end[name]
            assert rec.ledger('top_flux', name)[k] == rep.top_flux[name]
            assert rec.ledger('bottom_flux', name)[k] == rep.bottom_flux[name]
            assert rec.ledger('reaction_amounts', name)[k] == rep.reaction_amounts[name]
            assert rec.ledger('clamp_counts', name)[k] == float(rep.clamp_counts.by_species.get(name, 0))


# R3: Rollback (retry, reset, truncate, append last report on stepped model) (M3)
def test_r3_automatic_rollback_and_truncate():
    col = Column(length=4, dx=0.1, tend=1, dt=0.01, streaming=True, porosity=0.8)
    col.add_species('A', D=0.02 + 0.01 * col.x, init_conc=1, top=Fixed(1))
    col.set_boundary('A', top=Fixed(1.2))
    rec = Recorder(col)

    checkpoint = col.get_state()
    rec.append(col.step(0.01))
    assert list(rec.ledger('step_index')) == [1]
    assert list(rec.ledger('dt')) == [0.01]

    col.set_state(checkpoint)
    rec.append(col.step(0.005))
    rec.append(col.step(0.005))
    assert list(rec.ledger('step_index')) == [1, 2]
    assert list(rec.ledger('dt')) == [0.005, 0.005]
    assert list(rec.step_index) == [0, 1, 2]

    # Explicit truncate
    rec.truncate(1)
    assert list(rec.ledger('step_index')) == [1]
    assert list(rec.step_index) == [0, 1]
    # No-op truncate >= frontier
    rec.truncate(5)
    assert list(rec.ledger('step_index')) == [1]

    # Reset rollback
    col.reset()
    rec.append(col.step(0.005))
    assert list(rec.ledger('step_index')) == [1]
    assert list(rec.step_index) == [0, 1]

    # Construct on a stepped model and append that step's report
    col2 = make_column(streaming=True)
    col2.step(H)
    r2 = col2.step(H)
    rec2 = Recorder(col2)
    before_snap = rec2.concentration('A').copy()
    rec2.append(r2)
    assert list(rec2.step_index) == [2]
    assert list(rec2.ledger('step_index')) == [2]
    assert_bitwise(rec2.concentration('A'), before_snap)


# R4: Gap and stale report errors leave Recorder unchanged (M4)
def test_r4_gap_and_stale_reports_leave_recorder_unchanged():
    col = make_column(streaming=True)
    rec = Recorder(col)
    r1 = col.step(H)
    rec.append(r1)

    snap_before = rec.concentration('A').copy()
    steps_before = rec.ledger('step_index').copy()

    col.step(H)  # step 2 skipped
    r3 = col.step(H)  # step 3
    with pytest.raises(ValueError, match=r'^Recorder missed steps 2 to 2; append every committed StepReport$'):
        rec.append(r3)
    assert_bitwise(rec.concentration('A'), snap_before)
    assert_bitwise(rec.ledger('step_index'), steps_before)

    # Stale report (r1 while model is at step 3)
    msg_stale = (
        "append() needs the report of the step just committed (step_index 3), "
        "got step_index 1. Use Recorder.from_reports() for stored reports"
    )
    with pytest.raises(ValueError, match=f'^{re.escape(msg_stale)}$'):
        rec.append(r1)
    assert_bitwise(rec.concentration('A'), snap_before)
    assert_bitwise(rec.ledger('step_index'), steps_before)


# R5: Sediment budget closure and parity with MassBalance (M2, M7)
@pytest.mark.parametrize('kind', ['column', 'batch1', 'batch3'])
def test_r5_sediment_budget_closure_and_mass_balance_parity(kind):
    if kind == 'column':
        model = make_column(streaming=True, units=COLUMN_UNITS)
        width = H
    else:
        model = make_batch(streaming=True, N=1 if kind == 'batch1' else 3, units=BATCH_UNITS)
        width = 0.1

    rec = Recorder(model, every=2)
    for _ in range(5):
        rec.append(model.step(width))

    df = rec.budget()
    if kind == 'batch3':
        assert list(df.columns) == ['step_index', 't0', 't1', 'cell', 'species', 'term', 'amount', 'unit']
        assert df['cell'].dtype == np.int64
    else:
        assert list(df.columns) == ['step_index', 't0', 't1', 'species', 'term', 'amount', 'unit']

    mb = model.mass_balance()
    for name in ('A', 'B'):
        inv0 = rec.ledger('inventory_start', name)[0]
        inv_end = rec.ledger('inventory_end', name)[-1]
        np.testing.assert_allclose(inv0, mb[name].start, rtol=1e-14, atol=0)
        np.testing.assert_allclose(inv_end, mb[name].end, rtol=1e-14, atol=0)

        sub = df.loc[df['species'] == name]
        for s_idx in range(1, 6):
            step_sub = sub.loc[sub['step_index'] == s_idx]
            if kind == 'batch3':
                for c in range(3):
                    csub = step_sub.loc[step_sub['cell'] == c].set_index('term')['amount']
                    scale = max(abs(rec.ledger('inventory_start', name)[s_idx - 1, c]),
                                abs(rec.ledger('inventory_end', name)[s_idx - 1, c]),
                                float(csub.drop('residual').abs().sum()), 1e-15)
                    assert abs(csub['residual']) <= 1e-12 * scale
            else:
                ssub = step_sub.set_index('term')['amount']
                inv_s = float(np.asarray(rec.ledger('inventory_start', name)[s_idx - 1]).reshape(()))
                inv_e = float(np.asarray(rec.ledger('inventory_end', name)[s_idx - 1]).reshape(()))
                scale = max(abs(inv_s), abs(inv_e), float(ssub.drop('residual').abs().sum()), 1e-15)
                assert abs(ssub['residual']) <= 1e-12 * scale

        group_cols = ['cell', 'term'] if kind == 'batch3' else ['term']
        totals = sub.groupby(group_cols)['amount'].sum()
        for term in ('top_flux', 'bottom_flux', 'nonlocal_', 'reaction', 'clamp', 'henry', 'acid_base'):
            expected = getattr(mb[name], term)
            if kind == 'batch3':
                actual = np.array([totals[(c, term)] for c in range(3)])
                exp_arr = np.broadcast_to(expected, (3,))
                np.testing.assert_allclose(actual, exp_arr, rtol=1e-12, atol=1e-14)
            else:
                exp_val = float(np.asarray(expected).reshape(()))
                np.testing.assert_allclose(totals[term], exp_val, rtol=1e-12, atol=1e-14)


# R6: Reservoir and combined budgets, rate_amounts, and scope errors (M8)
def test_r6_reservoir_and_combined_budgets():
    col = make_reservoir_column(source_o2=0.05, H_o2=5.0, conc_o2=0.3, dt=0.02)
    rec = Recorder(col)

    dt = 0.02
    sources = [0.05, 0.05, -0.02]
    rec.append(col.step(dt))
    # One-shot conc reset on step 2
    col.set_boundary('O2', top=Reservoir(height=5.0, conc=0.35, source=0.05))
    rec.append(col.step(dt))
    # Different nonzero source on step 3
    col.set_boundary('O2', top=Reservoir(height=5.0, conc=None, source=-0.02))
    rec.append(col.step(dt))

    # Monolithic rate_amounts ledger works
    assert rec.ledger('rate_amounts', 'R_ox').shape == (3,)
    assert np.all(rec.ledger('rate_amounts', 'R_ox') > 0)

    res_df = rec.budget(scope='reservoir')
    comb_df = rec.budget(scope='combined')
    assert set(res_df['species']) == {'O2'}
    assert set(comb_df['species']) == {'O2'}

    for k, S in enumerate(sources, start=1):
        rsub = res_df.loc[res_df['step_index'] == k].set_index('term')['amount']
        assert list(rsub.index) == ['reservoir_delta', 'top_flux', 'nonlocal_', 'source', 'residual']
        np.testing.assert_allclose(rsub['source'], S * dt, rtol=1e-14, atol=0)
        rscale = max(float(rsub.drop('residual').abs().sum()), 1e-15)
        assert abs(rsub['residual']) <= 1e-12 * rscale

        csub = comb_df.loc[comb_df['step_index'] == k].set_index('term')['amount']
        assert list(csub.index) == [
            'inventory_change', 'reservoir_delta', 'source', 'bottom_flux',
            'reaction', 'clamp', 'henry', 'acid_base', 'residual',
        ]
        cscale = max(
            abs(rec.ledger('inventory_start', 'O2')[k - 1]),
            abs(rec.ledger('inventory_end', 'O2')[k - 1]),
            float(csub.drop('residual').abs().sum()),
            1e-15,
        )
        assert abs(csub['residual']) <= 1e-12 * cscale

    # Switch O2 off Reservoir for step 4: step 4 should be omitted from reservoir/combined
    col.set_boundary('O2', top=Fixed(0.3))
    rec.append(col.step(dt))
    res_df4 = rec.budget(scope='reservoir')
    assert sorted(res_df4['step_index'].unique().tolist()) == [1, 2, 3]

    # Non-reservoir species error
    msg_no_res_sp = "Species 'OM' has no Reservoir in any recorded step; scope='reservoir' needs one"
    with pytest.raises(ValueError, match=f'^{re.escape(msg_no_res_sp)}$'):
        rec.budget('OM', scope='reservoir')

    # Batch scope error
    batch = make_batch(streaming=True)
    brec = Recorder(batch)
    brec.append(batch.step(0.1))
    msg_no_res = (
        "scope='combined' requires a Column with a Reservoir top boundary; "
        "no recorded step has reservoir data"
    )
    with pytest.raises(ValueError, match=f'^{re.escape(msg_no_res)}$'):
        brec.budget(scope='combined')


# R7: Pickling and attach (M12, M13)
def test_r7_pickling_and_attach():
    col_ref = make_column(streaming=True, units=COLUMN_UNITS)
    col_res = make_column(streaming=True, units=COLUMN_UNITS)
    rec_ref = Recorder(col_ref, every=2)
    rec = Recorder(col_res, every=2)

    for _ in range(3):
        rec_ref.append(col_ref.step(H))
        rec.append(col_res.step(H))

    blob = pickle.dumps(rec)
    assert b'mappingproxy' not in blob
    globals_used = [
        arg for op, arg, _ in pickletools.genops(blob)
        if op.name in ('GLOBAL', 'SHORT_BINUNICODE', 'BINUNICODE') and isinstance(arg, str)
    ]
    assert 'porousmedialab.column' not in globals_used
    assert 'porousmedialab.batch' not in globals_used

    restored = pickle.loads(blob)
    assert restored.model is None
    if HAS_XARRAY:
        import xarray as xr
        xr.testing.assert_identical(restored.to_xarray(), rec.to_xarray())
        xr.testing.assert_identical(
            restored.to_xarray(cf_metadata=True, include_grid=True),
            rec.to_xarray(cf_metadata=True, include_grid=True),
        )
    assert restored.to_dataframe().equals(rec.to_dataframe())
    assert restored.budget().equals(rec.budget())
    assert restored.solver_stats().equals(rec.solver_stats())
    assert_bitwise(restored.ledger('top_flux', 'A'), rec.ledger('top_flux', 'A'))

    # Detached append raises
    msg_detached = "This Recorder has no model (it was unpickled). Call attach(model) to continue recording"
    with pytest.raises(RuntimeError, match=f'^{re.escape(msg_detached)}$'):
        restored.append(col_res.step(H))

    # Attach validation errors
    wrong_batch = make_batch(streaming=True)
    with pytest.raises(ValueError, match='class'):
        restored.attach(wrong_batch)
    wrong_n = Column(1.0, 0.25, 0.1, H, streaming=True, porosity=0.8)
    wrong_n.add_species('A', D=0.02, init_conc=1.0, top=Fixed(1.0))
    wrong_n.add_species('B', D=0.01, init_conc=0.5, top=Fixed(0.5))
    with pytest.raises(ValueError, match='N'):
        restored.attach(wrong_n)
    wrong_x = Column(2.0, 0.25, 0.1, H, streaming=True, porosity=0.8)
    wrong_x.add_species('A', D=0.02, init_conc=1.0, top=Fixed(1.0))
    wrong_x.add_species('B', D=0.01, init_conc=0.5, top=Fixed(0.5))
    with pytest.raises(ValueError, match='grid x'):
        restored.attach(wrong_x)
    missing_sp = Column(1.0, 0.125, 0.1, H, streaming=True, porosity=0.8)
    missing_sp.add_species('A', D=0.02, init_conc=1.0, top=Fixed(1.0))
    with pytest.raises(ValueError, match='missing recorded species'):
        restored.attach(missing_sp)

    # Re-attach to col_res (which already stepped to 4 above!) after stepping ref to 4
    rec_ref.append(col_ref.step(H))
    restored.attach(col_res)
    # col_res is at step 4, frontier is 3 -> step 4 is next!
    # We need step 4 report, so rollback col_res to step 3 via fresh model instead:
    col_clean = make_column(streaming=True, units=COLUMN_UNITS)
    for _ in range(3):
        col_clean.step(H)
    restored.attach(col_clean)
    for _ in range(2):
        restored.append(col_clean.step(H))
    rec_ref.append(col_ref.step(H))

    assert_bitwise(restored.concentration('A'), rec_ref.concentration('A'))
    assert_bitwise(restored.ledger('inventory_end', 'A'), rec_ref.ledger('inventory_end', 'A'))

    # keep_reports=True pickling raises once a report is stored
    col_kr = make_column(streaming=True)
    rec_kr = Recorder(col_kr, keep_reports=True)
    assert pickle.loads(pickle.dumps(rec_kr)).model is None
    rec_kr.append(col_kr.step(H))
    msg_kr = (
        "Recorder(keep_reports=True) holds StepReport objects, which cannot be pickled. "
        "Use keep_reports=False to pickle a Recorder"
    )
    with pytest.raises(TypeError, match=f'^{re.escape(msg_kr)}$'):
        pickle.dumps(rec_kr)


# R8 species selection scopes both snapshots and ledger
def test_r8_species_selection_scopes_ledger_and_snapshots():
    col = make_carbonate(True, method='rk4', kind='strang')
    rec = Recorder(col, species=['HCO3', 'DIC', 'HCO3'])
    for _ in range(3):
        rec.append(col.step(H))

    assert rec.species == ('DIC', 'HCO3')
    assert rec.ledger('inventory_end', 'DIC').shape == (3,)
    with pytest.raises(ValueError, match=r"^Unknown species 'A'\. Recorded: DIC$"):
        rec.ledger('inventory_end', 'A')
    with pytest.raises(ValueError, match=r"^Unknown species 'HCO3'\. Recorded: DIC$"):
        rec.ledger('inventory_end', 'HCO3')


# R9: solver_stats parity (batched_stiff, monolithic, scipy)
def test_r9_solver_stats_parity():
    # batched_stiff
    col_bs = make_column(streaming=True, method='batched_stiff')
    rec_bs = Recorder(col_bs)
    for _ in range(3):
        rec_bs.append(col_bs.step(H))
    st_bs = rec_bs.solver_stats()
    assert 'reaction_calls' in st_bs.columns
    assert 'monolithic_accepted_steps' not in st_bs.columns
    cum = col_bs.reaction_solver_stats
    for field in ('calls', 'rhs_calls', 'jac_calls', 'node_attempts', 'node_accepted', 'node_rejected'):
        assert int(st_bs[f'reaction_{field}'].sum()) == getattr(cum, field)
    assert int(st_bs['reaction_max_node_attempts'].max()) == cum.max_node_attempts
    assert st_bs['reaction_last_route'].iloc[-1] == cum.last_route

    # monolithic
    col_m = make_reservoir_column()
    rec_m = Recorder(col_m)
    for _ in range(3):
        rec_m.append(col_m.step(0.02))
    st_m = rec_m.solver_stats()
    assert 'monolithic_accepted_steps' in st_m.columns
    assert 'reaction_calls' not in st_m.columns
    mcum = col_m.monolithic_solver_stats
    for field in ('accepted_steps', 'rejected_steps', 'attempts', 'rhs_evals', 'jac_evals', 'lu_factorizations'):
        assert int(st_m[f'monolithic_{field}'].sum()) == getattr(mcum, field)
    assert float(st_m['monolithic_min_step'].min()) == mcum.min_step
    assert float(st_m['monolithic_max_step_taken'].max()) == mcum.max_step_taken
    assert st_m['monolithic_backend'].iloc[-1] == mcum.backend

    # scipy op-split has no reaction_ or monolithic_ columns
    col_sc = make_column(streaming=True, method='scipy')
    rec_sc = Recorder(col_sc)
    rec_sc.append(col_sc.step(H))
    st_sc = rec_sc.solver_stats()
    assert not any(c.startswith('reaction_') or c.startswith('monolithic_') for c in st_sc.columns)


# R10: Recorder.from_reports
def test_r10_from_reports(tmp_path):
    col = make_reservoir_column(source_o2=0.05)
    live = Recorder(col)
    reports = [live.append(col.step(0.02)) for _ in range(3)]

    replayed = Recorder.from_reports(col, reports)
    assert replayed.budget(scope='sediment').equals(live.budget(scope='sediment'))
    assert_bitwise(replayed.ledger('top_flux', 'O2'), live.ledger('top_flux', 'O2'))

    # Reservoir source is derived so residual is 0 by construction
    res_df = replayed.budget(scope='reservoir')
    assert np.all(res_df.loc[res_df['term'] == 'residual', 'amount'].to_numpy() == 0.0)
    np.testing.assert_allclose(
        replayed.ledger('reservoir_source', 'O2'),
        live.ledger('reservoir_source', 'O2'),
        rtol=1e-12,
        atol=1e-14,
    )

    # Empty snapshot errors
    msg_no_snap = "Recorder has no profile snapshots; Recorder.from_reports() records ledgers only"
    with pytest.raises(ValueError, match=f'^{re.escape(msg_no_snap)}$'):
        replayed.concentration('O2')
    with pytest.raises(ValueError, match=f'^{re.escape(msg_no_snap)}$'):
        replayed.to_dataframe()
    if HAS_XARRAY:
        with pytest.raises(ValueError, match=f'^{re.escape(msg_no_snap)}$'):
            replayed.to_xarray()
        if HAS_H5NETCDF:
            with pytest.raises(ValueError, match=f'^{re.escape(msg_no_snap)}$'):
                replayed.to_netcdf(tmp_path / 'empty.nc')

    # Gap raises
    with pytest.raises(ValueError, match=r'^Recorder missed steps 2 to 2; append every committed StepReport$'):
        Recorder.from_reports(col, [reports[0], reports[2]])

    # Non-report raises
    with pytest.raises(TypeError, match=r'^append\(\) expects the StepReport returned by step\(\), got int$'):
        Recorder.from_reports(col, [42])

    # Mismatched species raises
    other = make_column(streaming=True)
    other_rep = other.step(H)
    with pytest.raises(ValueError, match=r'^All reports must cover the same species$'):
        Recorder.from_reports(col, [reports[0], other_rep])

    # Continue live append from matching frontier
    r4 = col.step(0.02)
    assert replayed.append(r4) is r4
    assert list(replayed.ledger('step_index')) == [1, 2, 3, 4]


# R11: Lazy imports
def test_r11_lazy_imports():
    subprocess.run([sys.executable, '-c', '''
import sys
import porousmedialab
assert 'porousmedialab.recorder' not in sys.modules
import porousmedialab.recorder
for mod in ('porousmedialab.export', 'pandas', 'xarray', 'matplotlib'):
    assert mod not in sys.modules, mod
'''], check=True)


# R12: Argument errors
def test_r12_argument_errors():
    # Constructor errors
    with pytest.raises(TypeError, match=r'^Recorder\(\) needs a Batch or Column model, got int$'):
        Recorder(123)
    base_lab = object.__new__(Lab)
    with pytest.raises(TypeError, match=r'^Recorder\(\) needs a Batch or Column model, got Lab$'):
        Recorder(base_lab)

    hist_col = make_column(streaming=False)
    msg_hist = (
        "Recorder() requires streaming=True. History models store every step: "
        "use to_xarray() or to_dataframe()"
    )
    with pytest.raises(RuntimeError, match=f'^{re.escape(msg_hist)}$'):
        Recorder(hist_col)

    col = make_column(streaming=True, units=dict(length='cm', time='yr', concentration='µmol/L'))
    with pytest.raises(ValueError, match=r'^every must be a positive integer, got 0$'):
        Recorder(col, every=0)
    with pytest.raises(ValueError, match=r'^every must be a positive integer, got True$'):
        Recorder(col, every=True)
    with pytest.raises(ValueError, match=r'^keep_reports must be True or False, got 1$'):
        Recorder(col, keep_reports=1)
    with pytest.raises(TypeError, match=r'^species must be a name or an iterable of names, got 5$'):
        Recorder(col, species=5)
    with pytest.raises(ValueError, match=r'^species selection is empty$'):
        Recorder(col, species=[])
    with pytest.raises(ValueError, match=r"^Unknown species 'NOPE'\. Available: A, B$"):
        Recorder(col, species='NOPE')

    rec = Recorder(col)
    with pytest.raises(RuntimeError, match=r'^Recorder\(keep_reports=True\) is needed to keep StepReport objects$'):
        _ = rec.reports
    with pytest.raises(TypeError, match=r'^append\(\) expects the StepReport returned by step\(\), got str$'):
        rec.append('not-a-report')
    with pytest.raises(TypeError, match=r'^step_index must be an integer, got True$'):
        rec.truncate(True)
    with pytest.raises(ValueError, match=r'^step_index must be >= 0, got -1$'):
        rec.truncate(-1)
    with pytest.raises(ValueError, match=r"^Unknown species 'Z'\. Recorded: A, B$"):
        rec.concentration('Z')

    # Ledger errors
    with pytest.raises(ValueError, match=r"^Unknown ledger term 'bad'\. Terms: "):
        rec.ledger('bad')
    with pytest.raises(ValueError, match=r"^Ledger term 't0' takes no name$"):
        rec.ledger('t0', 'A')
    with pytest.raises(ValueError, match=r"^Ledger term 'top_flux' needs a name$"):
        rec.ledger('top_flux')
    with pytest.raises(ValueError, match=r"^Unknown species 'Z'\. Recorded: A, B$"):
        rec.ledger('top_flux', 'Z')
    with pytest.raises(ValueError, match=r"^Unknown rate 'R'\. Recorded: none$"):
        rec.ledger('rate_amounts', 'R')

    # Budget / to_dataframe / to_xarray errors
    with pytest.raises(ValueError, match=r"^scope must be 'sediment', 'reservoir' or 'combined'$"):
        rec.budget(scope='bad')
    msg_no_rates = "Recorder records no rate profiles; use ledger('rate_amounts', name) or budget()"
    with pytest.raises(ValueError, match=f'^{re.escape(msg_no_rates)}$'):
        rec.to_dataframe(include='rates')

    if HAS_XARRAY:
        batch = make_batch(streaming=True)
        brec = Recorder(batch)
        with pytest.raises(ValueError, match=r'^include_grid=True requires a Column; Batch has no spatial grid$'):
            brec.to_xarray(include_grid=True)


def test_r3_stepped_model_every_gt_1_rollback_preserves_snapshot(tmp_path):
    col = make_column(streaming=True, units=COLUMN_UNITS)
    col.step(H)
    r2 = col.step(H)
    assert col.step_index == 2

    rec = Recorder(col, every=3)
    assert list(rec.step_index) == [2]
    assert_bitwise(rec.concentration('A')[:, 0], col.state['A'])

    # Appending the already-committed step 2 rolls back step 2 and must keep a snapshot
    assert rec.append(r2) is r2
    assert list(rec.step_index) == [2]
    assert_bitwise(rec.concentration('A')[:, 0], col.state['A'])
    df = rec.to_dataframe('A')
    assert len(df) == col.N
    if HAS_XARRAY:
        ds = rec.to_xarray()
        assert ds.sizes['time'] == 1
        if HAS_H5NETCDF:
            assert rec.to_netcdf(tmp_path / 'stepped.nc') is None

    # Next multiple of every appends normally
    r3 = col.step(H)
    rec.append(r3)
    assert list(rec.step_index) == [2, 3]
    assert_bitwise(rec.concentration('A')[:, 1], col.state['A'])

    # Resetting to step 1 (not a multiple of 3) also retains a live snapshot
    col.reset()
    r1 = col.step(H)
    rec.append(r1)
    assert list(rec.step_index) == [1]
    assert_bitwise(rec.concentration('A')[:, 0], col.state['A'])


def test_r12_recorder_to_netcdf_round_trip(monkeypatch, tmp_path):
    xr = pytest.importorskip('xarray')
    pytest.importorskip('h5netcdf')

    col = make_column(streaming=True, units=dict(length='cm', time='yr', concentration='µmol/L'))
    rec = Recorder(col)
    for _ in range(3):
        rec.append(col.step(H))
    nc_path = tmp_path / 'rec.nc'
    assert rec.to_netcdf(nc_path) is None
    with xr.open_dataset(nc_path, engine='h5netcdf') as loaded:
        xr.testing.assert_identical(loaded, rec.to_xarray(cf_metadata=True))

    # Explicitly assert default engine='h5netcdf' and explicit engine pass-through
    recorded = []
    real_to_netcdf = xr.Dataset.to_netcdf

    def capture(self, path, **kwargs):
        recorded.append(dict(kwargs))
        return real_to_netcdf(self, path, **kwargs)

    monkeypatch.setattr(xr.Dataset, 'to_netcdf', capture)
    rec.to_netcdf(tmp_path / 'default_engine.nc')
    assert recorded[-1]['engine'] == 'h5netcdf'

    monkeypatch.setitem(sys.modules, 'h5netcdf', None)
    rec.to_netcdf(tmp_path / 'explicit_scipy.nc', engine='scipy')
    assert recorded[-1]['engine'] == 'scipy'


# R13: Read-only metadata properties (units, ledger_species, rate_names)
def test_r13_metadata_properties_pickle_attach_and_from_reports():
    # Op-split Column with units and carbonate diagnostics
    col_split = make_column(streaming=True, units=COLUMN_UNITS)
    rec_split = Recorder(col_split)
    assert isinstance(rec_split.units, MappingProxyType)
    assert dict(rec_split.units) == COLUMN_UNITS
    assert rec_split.ledger_species == ()
    assert rec_split.rate_names == ()
    with pytest.raises(TypeError):
        rec_split.units['time'] = 's'
    with pytest.raises(AttributeError):
        rec_split.units = {}
    with pytest.raises(AttributeError):
        rec_split.ledger_species = ('A',)
    with pytest.raises(AttributeError):
        rec_split.rate_names = ('R',)

    rec_split.append(col_split.step(H))
    assert rec_split.ledger_species == ('A', 'B')
    assert rec_split.rate_names == ()

    # Monolithic Column with rates and reservoir
    col_mono = make_reservoir_column(source_o2=0.05)
    rec_mono = Recorder(col_mono)
    assert dict(rec_mono.units) == COLUMN_UNITS
    assert rec_mono.ledger_species == ()
    assert rec_mono.rate_names == ()
    reports = [rec_mono.append(col_mono.step(0.02)) for _ in range(2)]
    assert rec_mono.ledger_species == ('O2', 'OM')
    assert rec_mono.rate_names == ('R_ox',)

    # Pickle round-trip preserves all three properties
    restored = pickle.loads(pickle.dumps(rec_mono))
    assert isinstance(restored.units, MappingProxyType)
    assert dict(restored.units) == COLUMN_UNITS
    assert restored.ledger_species == ('O2', 'OM')
    assert restored.rate_names == ('R_ox',)

    # attach() preserves all three properties (even if attached model has different units)
    other_mono = make_reservoir_column(source_o2=0.05)
    other_mono._units = {'length': 'm', 'time': 'd', 'concentration': 'mol/L'}
    restored.attach(other_mono)
    assert dict(restored.units) == COLUMN_UNITS
    assert restored.ledger_species == ('O2', 'OM')
    assert restored.rate_names == ('R_ox',)

    # from_reports populates units from model and ledger_species/rate_names from reports
    replayed = Recorder.from_reports(col_mono, reports)
    assert isinstance(replayed.units, MappingProxyType)
    assert dict(replayed.units) == COLUMN_UNITS
    assert replayed.ledger_species == ('O2', 'OM')
    assert replayed.rate_names == ('R_ox',)

    empty_replayed = Recorder.from_reports(col_mono, [])
    assert dict(empty_replayed.units) == COLUMN_UNITS
    assert empty_replayed.ledger_species == ()
    assert empty_replayed.rate_names == ()
