"""Public contracts for exporting stored model history."""
import pickle
import re
import subprocess
import sys

import numpy as np
import pytest

from porousmedialab import Batch, Column, saver


COLUMN_UNITS = dict(length='cm', time='yr', concentration='mmol/L')
BATCH_UNITS = dict(time='d', concentration='umol/L')


@pytest.fixture(scope='module')
def xr():
    return pytest.importorskip('xarray')


def make_batch(method='scipy', *, N=1, units=None, streaming=False):
    model = Batch(1, 0.1, ode_method=method, N=N, units=units, streaming=streaming)
    model.add_species('A', 1.0 if N == 1 else np.linspace(1, 2, N))
    model.add_species('B', 0.0)
    model.add_species('Temperature', 5.0)
    model.constants['k'] = 2.0
    model.rates['R'] = 'k*A'
    model.dcdt.update(A='-R', B='R')
    return model


def make_column(method='scipy', *, units=None, streaming=False):
    model = Column(10, 0.5, 1, 0.01, ode_method=method, units=units, streaming=streaming)
    model.add_species(0.8, 'O2', 1.0, 0.2, 0.25, 'dirichlet', 0.0, 'flux')
    model.add_species(0.2, 'OM', 1e-18, 1.0, 0.0, 'flux', 0.0, 'flux')
    model.constants['k'] = 1.0
    model.rates['R'] = 'k*OM*O2'
    model.dcdt.update(O2='-R', OM='-R')
    return model


def assert_bitwise(actual, expected):
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert actual.tobytes() == expected.tobytes()


BATCH_METHODS = ('scipy', 'scipy_sequential', 'rk4', 'butcher5', 'batched_stiff')
COLUMN_METHODS = ('scipy', 'rk4', 'batched_stiff')


@pytest.fixture(params=[
    *(pytest.param(('batch', method, cells), id=f'batch-{cells}-{method}')
      for cells in (1, 3) for method in BATCH_METHODS),
    *(pytest.param(('column', method, None), id=f'column-{method}')
      for method in COLUMN_METHODS),
])
def solved_model(request):
    model_type, method, cells = request.param
    if model_type == 'batch':
        model = make_batch(method, N=cells)
        dims = ('time',) if cells == 1 else ('cell', 'time')
    else:
        model = make_column(method)
        dims = ('x', 'time')
    model.solve(verbose=False)
    return model, dims


@pytest.fixture(params=[False, True], ids=['as-stored', 'reconstructed'])
def rate_history(request, solved_model):
    model, dims = solved_model
    if request.param:
        model.reconstruct_rates()
    return model, dims


def test_dataset_copies_stored_history(xr, rate_history):
    model, dims = rate_history
    expected = {name: record.concentration for name, record in model.species.items()}
    expected['R'] = model.estimated_rates['R']
    ds = model.to_xarray()
    assert list(ds.data_vars) == list(expected)
    assert set(ds.coords) == set(dims)
    assert_bitwise(ds.time.values, model.time)
    if 'cell' in dims:
        assert_bitwise(ds.cell.values, np.arange(model.N, dtype=np.int64))
        assert ds.cell.attrs == {'long_name': 'Cell'}
    if 'x' in dims:
        assert_bitwise(ds.x.values, model.x)
    for name, stored in expected.items():
        assert ds[name].dims == dims
        assert_bitwise(ds[name].values, stored[0] if dims == ('time',) else stored)
        assert not np.shares_memory(ds[name].values, stored)


def test_dataframe_copies_stored_concentrations(rate_history):
    model, dims = rate_history
    frame = model.to_dataframe()
    axis = dims[:-1]
    assert list(frame.columns) == ['time', *axis, 'species', 'value']
    assert list(frame.index) == list(range(len(frame)))
    rows_per_species = model.N * model.time.size
    assert list(frame['species']) == np.repeat(list(model.species), rows_per_species).tolist()
    for name, record in model.species.items():
        part = frame.loc[frame['species'] == name]
        assert_bitwise(part['time'].to_numpy(), model.time.repeat(model.N))
        assert_bitwise(part['value'].to_numpy(), record.concentration.T.ravel())
        if axis:
            coords = model.x if axis == ('x',) else np.arange(model.N, dtype=np.int64)
            assert_bitwise(part[axis[0]].to_numpy(), np.tile(coords, model.time.size))


@pytest.fixture
def diagnostic_column():
    model = Column(1, 0.05, 0.2, 0.01, units=COLUMN_UNITS)
    for name, initial in [('DIC', 2.0), ('TH2S', 0.1), ('Ca2', 1.0),
                          ('Bg', 0.2), ('Temperature', 10.0)]:
        model.add_species(1.0, name, 1.0, initial, initial, 'dirichlet', 0.0, 'flux')
    model.add_acid(['CO2', 'HCO3', 'CO3'], [6.35, 10.33], total='DIC')
    model.add_acid(['H2S', 'HS'], [7.0], total='TH2S')
    model.add_ion('Ca2', 2, read_only=True)
    model.add_background_charge('Bg')
    model.add_water_diagnostics()
    model.set_acid_base_constants(conc_to_molar=1e-3, pKw=np.full(model.N, 14.2))
    model.solve(verbose=False)
    return model


def test_dataset_acid_base_diagnostics(diagnostic_column, xr):
    model = diagnostic_column
    ds = model.to_xarray()
    assert list(ds.data_vars) == [*model.species, 'CO2', 'HCO3', 'CO3', 'H2S', 'HS', 'H', 'OH']
    for name in model.diagnostics:
        assert ds[name].attrs == {'kind': 'diagnostic', 'units': 'mmol/L'}
        assert_bitwise(ds[name].values, model.diagnostics[name].concentration)
    for name in ('pH', 'Temperature'):
        assert ds[name].attrs == {'kind': 'species'}
        assert_bitwise(ds[name].values, model.species[name].concentration)


def test_dataframe_selects_diagnostic(diagnostic_column):
    frame = diagnostic_column.to_dataframe('HS')
    assert set(frame['species']) == {'HS'}
    assert_bitwise(frame['value'].to_numpy(), diagnostic_column.diagnostics['HS'].concentration.T.ravel())


def test_legacy_acid_base_species(xr):
    model = Batch(1, 0.1, units=BATCH_UNITS)
    model.add_species('HAc', 1.0)
    model.add_species('Ac', 1.0)
    model.add_acid(['HAc', 'Ac'], pKa=[4.76], charge=0)
    model.add_species('Na', 0.5)
    model.add_ion('Na', 1)
    model.solve(verbose=False)
    ds = model.to_xarray()
    assert ds['pH'].attrs == {'kind': 'species'}
    assert ds['Ac'].attrs == {'kind': 'species', 'units': 'umol/L'}
    assert_bitwise(ds['pH'].values, model.pH.concentration[0])
    assert_bitwise(ds['Ac'].values, model.Ac.concentration[0])


@pytest.mark.parametrize('units, species_unit, rate_unit', [
    (BATCH_UNITS, {'units': 'umol/L'}, {'units': 'umol/L/d'}),
    ({'time': 'd'}, {}, {}),
    (None, {}, {}),
])
def test_batch_units(xr, units, species_unit, rate_unit):
    model = make_batch(units=units)
    model.solve(verbose=False)
    ds = model.to_xarray()
    assert ds['A'].attrs == {'kind': 'species', **species_unit}
    assert ds['B'].attrs == ds['A'].attrs
    assert ds['Temperature'].attrs == {'kind': 'species'}
    assert ds['R'].attrs == {'kind': 'rate', 'expression': 'k*A', **rate_unit}
    time_unit = {'units': 'd'} if units else {}
    assert ds.time.attrs == {'long_name': 'Time', **time_unit}
    assert ds.attrs == {'k': 2.0, **{f'units_{key}': val for key, val in (units or {}).items()}}


def test_column_units(xr):
    model = make_column(units=COLUMN_UNITS)
    model.solve(verbose=False)
    ds = model.to_xarray()
    assert ds.x.attrs == {'long_name': 'Depth', 'units': 'cm'}
    assert ds.time.attrs == {'long_name': 'Time', 'units': 'yr'}
    assert ds['O2'].attrs == {'kind': 'species', 'units': 'mmol/L'}
    assert ds['R'].attrs == {'kind': 'rate', 'expression': 'k*OM*O2', 'units': 'mmol/L/yr'}
    assert ds.attrs == {'k': 1.0, 'units_length': 'cm', 'units_time': 'yr',
                        'units_concentration': 'mmol/L'}


def test_constants_as_dataset_attributes(xr):
    model = make_batch(N=3)
    model.constants.update(
        scalar=np.float64(1.5), cell_k=np.array([1.0, 2.0, 3.0]), zero_dim=np.array(2),
        flag=True, flag_np=np.bool_(False), text='example', matrix=np.ones((2, 2)),
    )
    ds = model.to_xarray()
    assert ds.attrs['k'] == 2.0
    assert type(ds.attrs['scalar']) is float and ds.attrs['scalar'] == 1.5
    assert type(ds.attrs['zero_dim']) is int and ds.attrs['zero_dim'] == 2
    assert ds.attrs['flag'] == 'True'
    assert ds.attrs['flag_np'] == 'False'
    assert ds.attrs['text'] == 'example'
    assert ds.attrs['matrix'] == str(model.constants['matrix'])
    assert_bitwise(ds.attrs['cell_k'], model.constants['cell_k'])
    assert not np.shares_memory(ds.attrs['cell_k'], model.constants['cell_k'])


def test_dataset_rate_without_registered_expression(xr):
    model = make_batch()
    model.solve(verbose=False)
    del model.rates['R']
    ds = model.to_xarray()
    assert ds['R'].attrs == {'kind': 'rate'}
    assert_bitwise(ds['R'].values, model.estimated_rates['R'][0])


def test_dataframe_selection_keeps_requested_species_order():
    model = make_batch(N=3)
    model.solve(verbose=False)
    frame = model.to_dataframe(iter(['B', 'A', 'B']), time=0.5)
    assert list(frame.columns) == ['time', 'cell', 'species', 'value']
    assert list(frame['species']) == ['B'] * 3 + ['A'] * 3
    assert list(frame['cell']) == [0, 1, 2, 0, 1, 2]
    assert list(frame['time']) == [0.5] * 6
    assert_bitwise(frame['value'].to_numpy(), np.r_[model.B.concentration[:, 5],
                                                   model.A.concentration[:, 5]])


@pytest.mark.parametrize('depth, expected', [(5.2, 5.0), (0.25, 0.0), (-0.25, 0.0), (10.25, 10.0)])
def test_nearest_depth_and_grid_endpoints(depth, expected):
    frame = make_column().to_dataframe('O2', x=depth)
    assert set(frame['x']) == {expected}


@pytest.mark.parametrize('sequence', [list, tuple, np.array])
def test_selector_sequences_are_sorted_and_unique(sequence):
    model = make_column()
    model.solve(verbose=False)
    depths = sequence([9.9, 0.26, 0.24, 0.49])
    times = sequence([0.5, 0.004, 0.501])
    frame = model.to_dataframe('O2', x=depths, time=times)
    assert list(frame['x']) == [0.0, 0.5, 10.0] * 2
    assert list(frame['time']) == [0.0] * 3 + [0.5] * 3
    expected = model.O2.concentration[np.ix_([0, 1, 20], [0, 50])].T.ravel()
    assert_bitwise(frame['value'].to_numpy(), expected)


def test_single_time_node():
    model = Batch(0, 0.1)
    model.add_species('A', 1.0)
    assert list(model.to_dataframe(time=0)['value']) == [1.0]
    with pytest.raises(ValueError, match=r'^time=0.01 is outside the model grid 0 to 0$'):
        model.to_dataframe(time=0.01)


@pytest.mark.parametrize('options, error, message', [
    ({'species': 'CH4'}, ValueError, "Unknown species 'CH4'. Available: O2, OM"),
    ({'species': 'R'}, ValueError,
     "Unknown species 'R'. It is a rate; rates are exported by to_xarray(). Available: O2, OM"),
    ({'species': 5}, TypeError, "species must be a name or an iterable of names, got 5"),
    ({'species': ['O2', 5]}, TypeError, "species must be a name or an iterable of names, got 5"),
    ({'species': []}, ValueError, 'species selection is empty'),
    ({'x': []}, ValueError, 'x selection is empty'),
    ({'time': ()}, ValueError, 'time selection is empty'),
    ({'x': np.nan}, ValueError, 'x must be finite, got nan'),
    ({'time': np.inf}, ValueError, 'time must be finite, got inf'),
    ({'x': 10.3}, ValueError, 'x=10.3 is outside the model grid 0 to 10'),
    ({'x': -0.3}, ValueError, 'x=-0.3 is outside the model grid 0 to 10'),
    ({'time': 1.1}, ValueError, 'time=1.1 is outside the model grid 0 to 1'),
])
def test_dataframe_bad_selection(options, error, message):
    with pytest.raises(error, match=f'^{re.escape(message)}$'):
        make_column().to_dataframe(**options)


@pytest.mark.parametrize('selector', ['5', b'5', True, 1 + 2j, [0, True], [[1.0]],
                                      [0, [1.0]], np.array([1], dtype=object)])
def test_dataframe_rejects_nonreal_selectors(selector):
    message = f'x must be a real number or a sequence of real numbers, got {selector!r}'
    with pytest.raises(TypeError, match=f'^{re.escape(message)}$'):
        make_column().to_dataframe(x=selector)


@pytest.mark.parametrize('cells', [1, 3])
def test_batch_has_no_depth_selector(cells):
    with pytest.raises(ValueError, match=r'^Batch has no x coordinate; x must be None$'):
        make_batch(N=cells).to_dataframe(x=1.0)


@pytest.fixture(params=['single-cell', 'multi-cell', 'column'])
def saved_history(request, tmp_path):
    if request.param == 'column':
        model = make_column(units=COLUMN_UNITS)
    else:
        model = make_batch(N=1 if request.param == 'single-cell' else 3, units=BATCH_UNITS)
    model.solve(verbose=False)
    path = tmp_path / 'results.h5'
    model.save_results_in_hdf5(path)
    return model, path, request.param == 'single-cell'


def test_hdf5_dataframe_parity(saved_history):
    model, path, _ = saved_history
    saved = saver.load_dict_from_hdf5(path)
    frame = model.to_dataframe()
    for name, concentrate in saved['concentrations'].items():
        rows = frame.loc[frame['species'] == name]
        assert_bitwise(rows['time'].to_numpy(), saved['time'].repeat(model.N))
        assert_bitwise(rows['value'].to_numpy(), concentrate.T.ravel())


def test_hdf5_dataset_parity(xr, saved_history):
    model, path, squeeze = saved_history
    saved = saver.load_dict_from_hdf5(path)
    ds = model.to_xarray()
    assert_bitwise(ds.time.values, saved['time'])
    for group in ('concentrations', 'estimated_rates'):
        for name, values in saved[group].items():
            assert_bitwise(ds[name].values, values[0] if squeeze else values)
    assert ds['R'].attrs['expression'] == saved['rates']['R']
    assert str(ds.attrs['k']) == saved['parameters']['k']
    assert {name[6:]: value for name, value in ds.attrs.items() if name.startswith('units_')} == (
        saver.load_units_from_hdf5(path)
    )


@pytest.mark.parametrize('make_model', [make_batch, make_column])
@pytest.mark.parametrize('package, method', [('xarray', 'to_xarray'), ('pandas', 'to_dataframe')])
def test_streaming_is_rejected_before_import(monkeypatch, make_model, package, method):
    model = make_model(streaming=True)
    monkeypatch.setitem(sys.modules, package, None)
    with pytest.raises(RuntimeError, match=rf'^{method}\(\) requires streaming=False$'):
        getattr(model, method)()


def test_unsolved_dataframe():
    model = make_batch(N=2)
    frame = model.to_dataframe()
    assert len(frame) == 3 * 2 * 11
    rows = frame.loc[frame['species'] == 'A', 'value']
    assert_bitwise(rows.to_numpy(), model.A.concentration.T.ravel())


def test_empty_model_dataframe():
    frame = Batch(1, 0.1).to_dataframe()
    assert list(frame.columns) == ['time', 'species', 'value']
    assert frame.empty


def test_unsolved_dataset(xr):
    model = make_batch(N=2)
    ds = model.to_xarray()
    assert list(ds.data_vars) == ['A', 'B', 'Temperature']
    assert_bitwise(ds['A'].values, model.A.concentration)


def test_internal_time_species_is_excluded(xr, tmp_path):
    model = make_batch()
    model.pre_run_methods()
    assert 'TIME' in model.species
    model.save_results_in_hdf5(tmp_path / 'manual.h5')
    assert 'TIME' in saver.load_dict_from_hdf5(tmp_path / 'manual.h5')['concentrations']
    assert 'TIME' not in model.to_xarray().data_vars
    assert 'TIME' not in set(model.to_dataframe()['species'])


def test_dataset_coordinate_name_conflict(xr):
    model = make_column()
    with pytest.warns(UserWarning, match="Species 'time' shadows a model attribute"):
        model.add_species(1.0, 'time', 1.0, 2.0, 2.0, 'dirichlet', 0.0, 'flux')
    message = "Cannot export species 'time': the name is used by the 'time' coordinate. Rename the species."
    with pytest.raises(ValueError, match=f'^{re.escape(message)}$'):
        model.to_xarray()
    rows = model.to_dataframe('time')
    assert_bitwise(rows['value'].to_numpy(), model.species['time'].concentration.T.ravel())


@pytest.fixture
def rate_name_conflict():
    model = make_batch()
    model.rates['A'] = '0*B'
    model.solve(verbose=False)
    return model


def test_dataset_rate_name_conflict(xr, rate_name_conflict):
    message = "Cannot export 'A': it is both a species and a rate. Rename one of them."
    with pytest.raises(ValueError, match=f'^{re.escape(message)}$'):
        rate_name_conflict.to_xarray()


def test_dataframe_uses_concentration_when_rate_has_same_name(rate_name_conflict):
    model = rate_name_conflict
    assert_bitwise(model.to_dataframe('A')['value'].to_numpy(), model.A.concentration[0])


@pytest.mark.parametrize('name', ['units_length', 'units_time', 'units_concentration'])
def test_dataset_unit_attribute_conflict(xr, name):
    model = make_batch()
    model.constants[name] = 1.0
    message = f"Constant {name!r} has the name of a unit attribute. Rename the constant to export the model."
    with pytest.raises(ValueError, match=f'^{re.escape(message)}$'):
        model.to_xarray()
    assert set(model.to_dataframe()['species']) == {'A', 'B', 'Temperature'}


def test_dataset_cell_name_conflict_depends_on_actual_dimensions(xr):
    multi = Batch(1, 0.1, N=2)
    multi.add_species('cell', 2.0)
    message = "Cannot export species 'cell': the name is used by the 'cell' coordinate. Rename the species."
    with pytest.raises(ValueError, match=f'^{re.escape(message)}$'):
        multi.to_xarray()
    assert set(multi.to_dataframe()['species']) == {'cell'}

    single = Batch(1, 0.1)
    single.add_species('cell', 2.0)
    single.add_species('x', 3.0)
    assert list(single.to_xarray().data_vars) == ['cell', 'x']
    assert list(single.to_dataframe()['species'].unique()) == ['cell', 'x']


@pytest.mark.parametrize('name', ['to_xarray', 'to_dataframe'])
def test_species_named_after_export_method_warns(name):
    model = Batch(1, 0.1)
    with pytest.warns(UserWarning, match=f"Species '{name}' shadows a model attribute"):
        model.add_species(name, 2.0)
    assert callable(getattr(model, name))
    assert model.species[name].concentration[0, 0] == 2.0


def export_state(model):
    """Snapshot result and solver arrays without serializing the live solver."""
    arrays = {name: {key: value for key, value in record.items() if isinstance(value, np.ndarray)}
              for name, record in model.species.items()}
    return pickle.dumps((
        tuple(vars(model)), arrays,
        model.estimated_rates, model.profiles, model.constants, model.time,
        model.x if isinstance(model, Column) else None,
    ))


def test_export_and_edits_leave_model_unchanged(xr, monkeypatch):
    model = make_column()
    model.solve(verbose=False)
    model.constants['cell_k'] = np.arange(model.N, dtype=float)

    def unexpected_reconstruction(self):
        pytest.fail('Export attempted to reconstruct rates')

    monkeypatch.setattr(Column, 'reconstruct_rates', unexpected_reconstruction)
    before = export_state(model)
    ds = model.to_xarray()
    frame = model.to_dataframe()
    assert export_state(model) == before
    assert not np.shares_memory(ds.x.values, model.x)
    assert not np.shares_memory(ds.time.values, model.time)

    ds['O2'].values[:] = -1.0
    ds['R'].values[:] = -2.0
    ds.attrs['cell_k'][:] = -5.0
    frame.iloc[:, [0, 1, 3]] = -6.0
    assert export_state(model) == before


@pytest.mark.parametrize('package, method, hint', [
    ('xarray', 'to_xarray', 'pip install xarray (or pip install "porousmedialab[export]")'),
    ('pandas', 'to_dataframe', 'pip install pandas'),
    ('xarray', 'to_netcdf', 'pip install xarray (or pip install "porousmedialab[export]")'),
    ('h5netcdf', 'to_netcdf', 'pip install h5netcdf (or pip install "porousmedialab[export]")'),
])
def test_missing_dependency_install_hint(monkeypatch, tmp_path, package, method, hint):
    import types

    model = make_batch()
    if package == 'h5netcdf':
        monkeypatch.setitem(sys.modules, 'xarray', types.ModuleType('xarray'))
    monkeypatch.setitem(sys.modules, package, None)
    message = f"{method}() requires the optional package '{package}'. Install it with: {hint}"
    args = (tmp_path / 'out.nc',) if method == 'to_netcdf' else ()
    with pytest.raises(ImportError, match=f'^{re.escape(message)}$') as error:
        getattr(model, method)(*args)
    assert isinstance(error.value.__cause__, ModuleNotFoundError)
    assert error.value.__cause__.name == package


@pytest.fixture(params=['column', 'batch'])
def netcdf_model(request, diagnostic_column):
    if request.param == 'column':
        return diagnostic_column
    model = make_batch(N=3, units=BATCH_UNITS)
    model.constants['cell_k'] = np.array([1.0, 2.0, 3.0])
    model.rates['R'] = '(cell_k + k)*A'
    model.solve(verbose=False)
    return model


def test_scipy_netcdf_round_trip(xr, netcdf_model, tmp_path):
    ds = netcdf_model.to_xarray()
    path = tmp_path / 'export.nc'
    ds.to_netcdf(path, engine='scipy')
    with xr.open_dataset(path, engine='scipy') as loaded:
        xr.testing.assert_identical(loaded, ds)
        for name in ds.data_vars:
            assert_bitwise(loaded[name].values, ds[name].values)


def test_species_rate_of_change_matches_dataset_diff(xr):
    model = make_batch()
    model.solve(verbose=False)
    model.reconstruct_rates()
    ds = model.to_xarray()
    delta = ds['A'].diff('time') / model.dt
    assert_bitwise(delta.time.values, model.time[1:])
    assert_bitwise(delta.values, model.A.rates[0])


def test_lab_import_keeps_export_dependencies_lazy():
    subprocess.run([sys.executable, '-c', '''
import sys
import porousmedialab.lab
for module in ('porousmedialab.export', 'xarray', 'pandas', 'matplotlib'):
    assert module not in sys.modules, module
'''], check=True)


def test_dataframe_include_rates_and_all(diagnostic_column):
    model = make_column('rk4', units=COLUMN_UNITS)
    model.solve(verbose=False)

    rates_df = model.to_dataframe(include='rates')
    assert list(rates_df.columns) == ['time', 'x', 'species', 'kind', 'value']
    assert list(rates_df['species'].unique()) == ['R']
    assert set(rates_df['kind']) == {'rate'}
    assert_bitwise(rates_df['value'].to_numpy(), model.estimated_rates['R'].T.ravel())

    all_df = model.to_dataframe(include='all')
    assert list(all_df.columns) == ['time', 'x', 'species', 'kind', 'value']
    assert list(all_df['species'].unique()) == ['O2', 'OM', 'R']
    assert set(all_df.loc[all_df['species'] == 'O2', 'kind']) == {'species'}
    assert set(all_df.loc[all_df['species'] == 'R', 'kind']) == {'rate'}
    assert_bitwise(
        all_df.loc[all_df['species'] == 'R', 'value'].to_numpy(),
        model.estimated_rates['R'].T.ravel(),
    )

    diag_all = diagnostic_column.to_dataframe(['DIC', 'HCO3'], include='all', units=True)
    assert list(diag_all.columns) == ['time', 'x', 'species', 'kind', 'value', 'unit']
    assert set(diag_all.loc[diag_all['species'] == 'DIC', 'kind']) == {'species'}
    assert set(diag_all.loc[diag_all['species'] == 'HCO3', 'kind']) == {'diagnostic'}
    assert set(diag_all['unit']) == {'mmol/L'}


def test_dataframe_include_errors_and_empty_rates(rate_name_conflict):
    col = make_column('rk4')
    col.solve(verbose=False)

    with pytest.raises(ValueError, match=r"^include must be 'species', 'rates' or 'all', got 'bad'$"):
        col.to_dataframe(include='bad')
    with pytest.raises(ValueError, match=r"^units must be True or False, got 1$"):
        col.to_dataframe(units=1)

    msg_rate_hint = "Unknown rate 'O2'. It is a species; use include='species' or include='all'. Available: R"
    with pytest.raises(ValueError, match=f'^{re.escape(msg_rate_hint)}$'):
        col.to_dataframe('O2', include='rates')

    msg_unknown_rate = "Unknown rate 'NOPE'. Available: R"
    with pytest.raises(ValueError, match=f'^{re.escape(msg_unknown_rate)}$'):
        col.to_dataframe('NOPE', include='rates')

    msg_unknown_all = "Unknown name 'NOPE'. Available: O2, OM, R"
    with pytest.raises(ValueError, match=f'^{re.escape(msg_unknown_all)}$'):
        col.to_dataframe('NOPE', include='all')

    msg_collision = "Cannot export 'A': it is both a species and a rate. Rename one of them."
    with pytest.raises(ValueError, match=f'^{re.escape(msg_collision)}$'):
        rate_name_conflict.to_dataframe(include='all')

    no_rates = Batch(1, 0.5)
    no_rates.add_species('A', 1.0)
    empty_rates = no_rates.to_dataframe(include='rates')
    assert empty_rates.empty
    assert list(empty_rates.columns) == ['time', 'species', 'kind', 'value']


@pytest.mark.parametrize('units', [BATCH_UNITS, None])
def test_dataframe_units_column_matches_xarray(xr, units):
    batch = make_batch('rk4', N=2, units=units)
    batch.solve(verbose=False)
    ds = batch.to_xarray()
    df = batch.to_dataframe(include='all', units=True)
    assert list(df.columns) == ['time', 'cell', 'species', 'kind', 'value', 'unit']
    for name in ('A', 'B', 'Temperature', 'R'):
        expected_unit = ds[name].attrs.get('units')
        observed = df.loc[df['species'] == name, 'unit'].tolist()
        assert all(val == expected_unit for val in observed)

    col = make_column('rk4', units=COLUMN_UNITS if units else None)
    col.solve(verbose=False)
    cds = col.to_xarray()
    cdf = col.to_dataframe(include='all', units=True)
    assert list(cdf.columns) == ['time', 'x', 'species', 'kind', 'value', 'unit']
    for name in ('O2', 'OM', 'R'):
        expected_unit = cds[name].attrs.get('units')
        observed = cdf.loc[cdf['species'] == name, 'unit'].tolist()
        assert all(val == expected_unit for val in observed)


def test_xarray_cf_metadata_and_validation(xr):
    import porousmedialab

    col = make_column(units=COLUMN_UNITS)
    col.solve(verbose=False)
    ds_cf = col.to_xarray(cf_metadata=True)
    assert ds_cf.x.attrs == {
        'long_name': 'Depth',
        'units': 'cm',
        'axis': 'Z',
        'positive': 'down',
        'standard_name': 'depth',
    }
    assert ds_cf.time.attrs == {'long_name': 'Time', 'units': 'yr', 'axis': 'T'}
    assert 'Conventions' not in ds_cf.attrs
    assert ds_cf.attrs['pml_version'] == porousmedialab.__version__
    assert list(ds_cf.attrs)[-1] == 'pml_version'

    batch = make_batch(N=3, units=BATCH_UNITS)
    batch.solve(verbose=False)
    bds = batch.to_xarray(cf_metadata=True)
    assert bds.cell.attrs == {'long_name': 'Cell'}
    assert bds.time.attrs == {'long_name': 'Time', 'units': 'd', 'axis': 'T'}
    assert bds.attrs['pml_version'] == porousmedialab.__version__

    batch.constants['pml_version'] = 'custom'
    assert batch.to_xarray(cf_metadata=False).attrs['pml_version'] == 'custom'
    msg = ("Constant 'pml_version' has the name of a metadata attribute. "
           "Rename the constant to export the model with cf_metadata=True.")
    with pytest.raises(ValueError, match=f'^{re.escape(msg)}$'):
        batch.to_xarray(cf_metadata=True)

    with pytest.raises(ValueError, match=r"^cf_metadata must be True or False, got 1$"):
        col.to_xarray(cf_metadata=1)
    with pytest.raises(ValueError, match=r"^include_grid must be True or False, got 'yes'$"):
        col.to_xarray(include_grid='yes')


def test_xarray_include_grid(xr):
    from porousmedialab import Fixed, NoFlux, stretched_grid

    uniform = Column(10, 0.5, 0.2, 0.05, porosity=0.8, units=COLUMN_UNITS)
    uniform.add_species('O2', D=1.0, init_conc=0.2, top=Fixed(0.25), bottom=NoFlux())
    uniform.solve(verbose=False)
    ds = uniform.to_xarray(include_grid=True)
    assert 'porosity' in ds.coords and 'control_volumes' in ds.coords
    assert ds.porosity.dims == ('x',)
    assert ds.control_volumes.dims == ('x',)
    assert_bitwise(ds.porosity.values, np.full(uniform.N, 0.8, dtype=np.float64))
    assert_bitwise(ds.control_volumes.values, uniform.control_volumes)
    assert not np.shares_memory(ds.control_volumes.values, uniform.control_volumes)
    assert ds.porosity.attrs == {'long_name': 'Porosity'}
    assert ds.control_volumes.attrs == {'long_name': 'Control volume width', 'units': 'cm'}

    grid = stretched_grid(5.0, 0.1, 0.5, growth=1.2)
    stretched = Column.from_grid(grid, 0.2, 0.05)
    stretched.add_species(0.7, 'O2', 1.0, 0.2, 0.25, 'dirichlet', 0.0, 'flux')
    stretched.solve(verbose=False)
    sds = stretched.to_xarray(include_grid=True)
    assert 'porosity' not in sds.coords
    assert 'control_volumes' in sds.coords
    assert_bitwise(sds.control_volumes.values, stretched.control_volumes)
    assert sds.control_volumes.attrs == {'long_name': 'Control volume width'}

    msg_batch = "include_grid=True requires a Column; Batch has no spatial grid"
    with pytest.raises(ValueError, match=f'^{re.escape(msg_batch)}$'):
        make_batch().to_xarray(include_grid=True)

    collide = Column(4, 1.0, 0.2, 0.1, porosity=0.8)
    with pytest.warns(UserWarning, match="Species 'porosity' shadows a model attribute"):
        collide.add_species('porosity', D=1.0, init_conc=0.2, top=Fixed(0.2), bottom=NoFlux())
    msg_collide = "Cannot export species 'porosity': the name is used by the 'porosity' coordinate. Rename the species."
    with pytest.raises(ValueError, match=f'^{re.escape(msg_collide)}$'):
        collide.to_xarray(include_grid=True)


def test_to_netcdf_h5netcdf_round_trip_and_engine_routing(xr, monkeypatch, tmp_path):
    pytest.importorskip('h5netcdf')

    col = make_column(units=dict(length='cm', time='yr', concentration='µmol/L'))
    col.solve(verbose=False)
    col_path = tmp_path / 'col.nc'
    assert col.to_netcdf(col_path) is None
    with xr.open_dataset(col_path, engine='h5netcdf') as loaded:
        xr.testing.assert_identical(loaded, col.to_xarray(cf_metadata=True))

    batch = make_batch(N=3, units=BATCH_UNITS)
    batch.solve(verbose=False)
    batch_path = tmp_path / 'batch.nc'
    assert batch.to_netcdf(batch_path) is None
    with xr.open_dataset(batch_path, engine='h5netcdf') as loaded:
        xr.testing.assert_identical(loaded, batch.to_xarray(cf_metadata=True))
        assert loaded.cell.dtype == np.int64

    recorded = []
    real_to_netcdf = xr.Dataset.to_netcdf

    def capture(self, path, **kwargs):
        recorded.append(dict(kwargs))
        return real_to_netcdf(self, path, **kwargs)

    monkeypatch.setattr(xr.Dataset, 'to_netcdf', capture)
    col.to_netcdf(tmp_path / 'default_engine.nc')
    assert recorded[-1]['engine'] == 'h5netcdf'

    monkeypatch.setitem(sys.modules, 'h5netcdf', None)
    col.to_netcdf(tmp_path / 'explicit_scipy.nc', engine='scipy')
    assert recorded[-1]['engine'] == 'scipy'


def test_to_netcdf_rejects_streaming_before_import(monkeypatch, tmp_path):
    model = make_column(streaming=True)
    monkeypatch.setitem(sys.modules, 'xarray', None)
    monkeypatch.setitem(sys.modules, 'h5netcdf', None)
    with pytest.raises(RuntimeError, match=r'^to_netcdf\(\) requires streaming=False$'):
        model.to_netcdf(tmp_path / 'fail.nc')
