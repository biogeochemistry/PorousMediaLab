"""Tests for HDF5 save/load functionality."""

import h5py
import pytest
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from porousmedialab.batch import Batch
from porousmedialab.column import Column
from porousmedialab.saver import (
    save_dict_to_hdf5,
    load_dict_from_hdf5,
    load_units_from_hdf5,
    recursively_save_dict_contents_to_group,
    recursively_load_dict_contents_from_group
)


class TestSaveDictToHdf5:
    """Tests for saving dictionaries to HDF5."""

    def test_save_simple_dict(self, temp_hdf5_file):
        """Should save a simple dictionary."""
        data = {'x': np.array([1, 2, 3]), 'y': np.array([4.0, 5.0, 6.0])}
        save_dict_to_hdf5(data, str(temp_hdf5_file))
        assert temp_hdf5_file.exists()

    def test_save_string(self, temp_hdf5_file):
        """Should save string values."""
        data = {'name': 'test_string'}
        save_dict_to_hdf5(data, str(temp_hdf5_file))
        loaded = load_dict_from_hdf5(str(temp_hdf5_file))
        # HDF5 stores strings as bytes
        assert loaded['name'] == b'test_string' or loaded['name'] == 'test_string'

    def test_save_bytes(self, temp_hdf5_file):
        """Should save byte strings."""
        data = {'data': b'byte_string'}
        save_dict_to_hdf5(data, str(temp_hdf5_file))
        loaded = load_dict_from_hdf5(str(temp_hdf5_file))
        assert loaded['data'] == b'byte_string'

    def test_save_numpy_array(self, temp_hdf5_file):
        """Should save numpy arrays."""
        data = {'arr': np.arange(100).reshape(10, 10)}
        save_dict_to_hdf5(data, str(temp_hdf5_file))
        loaded = load_dict_from_hdf5(str(temp_hdf5_file))
        assert_array_equal(loaded['arr'], data['arr'])

    def test_save_nested_dict(self, temp_hdf5_file):
        """Should save nested dictionaries."""
        data = {
            'level1': {
                'level2': {
                    'data': np.array([1, 2, 3])
                }
            }
        }
        save_dict_to_hdf5(data, str(temp_hdf5_file))
        loaded = load_dict_from_hdf5(str(temp_hdf5_file))
        assert_array_equal(loaded['level1']['level2']['data'], [1, 2, 3])

    def test_save_int64(self, temp_hdf5_file):
        """Should save np.int64 values."""
        data = {'value': np.int64(42)}
        save_dict_to_hdf5(data, str(temp_hdf5_file))
        loaded = load_dict_from_hdf5(str(temp_hdf5_file))
        assert loaded['value'] == 42

    def test_save_float64(self, temp_hdf5_file):
        """Should save np.float64 values."""
        data = {'value': np.float64(3.14159)}
        save_dict_to_hdf5(data, str(temp_hdf5_file))
        loaded = load_dict_from_hdf5(str(temp_hdf5_file))
        assert_allclose(loaded['value'], 3.14159)

    def test_save_unsupported_type_raises(self, temp_hdf5_file):
        """Should raise ValueError for unsupported types."""
        data = {'bad': [1, 2, 3]}  # Python list not supported
        with pytest.raises(ValueError, match="Cannot save"):
            save_dict_to_hdf5(data, str(temp_hdf5_file))


class TestLoadDictFromHdf5:
    """Tests for loading dictionaries from HDF5."""

    def test_roundtrip_simple(self, temp_hdf5_file):
        """Data should survive save/load roundtrip."""
        original = {
            'a': np.array([1.0, 2.0, 3.0]),
            'b': np.array([[1, 2], [3, 4]])
        }
        save_dict_to_hdf5(original, str(temp_hdf5_file))
        loaded = load_dict_from_hdf5(str(temp_hdf5_file))

        assert_array_equal(loaded['a'], original['a'])
        assert_array_equal(loaded['b'], original['b'])

    def test_roundtrip_nested(self, temp_hdf5_file):
        """Nested dicts should survive roundtrip."""
        original = {
            'outer': {
                'inner': np.arange(10)
            },
            'flat': np.array([1.0])
        }
        save_dict_to_hdf5(original, str(temp_hdf5_file))
        loaded = load_dict_from_hdf5(str(temp_hdf5_file))

        assert_array_equal(loaded['outer']['inner'], original['outer']['inner'])
        assert_array_equal(loaded['flat'], original['flat'])

    def test_roundtrip_mixed_types(self, temp_hdf5_file):
        """Mixed types should survive roundtrip."""
        original = {
            'string': 'hello',
            'array': np.array([1, 2, 3]),
            'scalar': np.float64(42.0)
        }
        save_dict_to_hdf5(original, str(temp_hdf5_file))
        loaded = load_dict_from_hdf5(str(temp_hdf5_file))

        assert_array_equal(loaded['array'], original['array'])
        assert_allclose(loaded['scalar'], 42.0)


class TestHdf5Integration:
    """Integration tests simulating real usage patterns."""

    def test_save_simulation_results(self, temp_hdf5_file):
        """Test saving typical simulation results."""
        results = {
            'time': np.linspace(0, 1, 101),
            'concentrations': {
                'O2': np.random.rand(10, 101),
                'CO2': np.random.rand(10, 101)
            },
            'parameters': {
                'k': '1.5',
                'D': '1e-5'
            }
        }

        save_dict_to_hdf5(results, str(temp_hdf5_file))
        loaded = load_dict_from_hdf5(str(temp_hdf5_file))

        assert_array_equal(loaded['time'], results['time'])
        assert_array_equal(
            loaded['concentrations']['O2'],
            results['concentrations']['O2']
        )

    def test_overwrite_existing_file(self, temp_hdf5_file):
        """Saving to existing file should overwrite."""
        data1 = {'x': np.array([1, 2, 3])}
        save_dict_to_hdf5(data1, str(temp_hdf5_file))

        data2 = {'y': np.array([4, 5, 6])}
        save_dict_to_hdf5(data2, str(temp_hdf5_file))

        loaded = load_dict_from_hdf5(str(temp_hdf5_file))
        assert 'y' in loaded
        # x should be gone since file was overwritten
        assert 'x' not in loaded


METHODS = ['scipy', 'scipy_sequential', 'rk4', 'butcher5']


class TestStringAndGroupRoundTrip:
    """UTF-8 strings load as str and empty dictionaries survive a round trip."""

    @pytest.mark.parametrize('value', ['hello', '', 'µmol/L Δ'],
                             ids=['ascii', 'empty', 'non_ascii'])
    def test_str_datasets_load_as_str(self, tmp_path, value):
        path = str(tmp_path / 'strings.h5')
        save_dict_to_hdf5({'text': value, 'nested': {'text': value},
                           'raw': b'raw', 'not_utf8': b'\x80\xffabc',
                           'number': np.float64(1.5)}, path)

        loaded = load_dict_from_hdf5(path)

        assert type(loaded['text']) is str and loaded['text'] == value
        assert type(loaded['nested']['text']) is str
        assert loaded['nested']['text'] == value
        assert type(loaded['raw']) is bytes and loaded['raw'] == b'raw'
        assert loaded['not_utf8'] == b'\x80\xffabc'
        assert type(loaded['number']) is np.float64

    def test_string_arrays_decode_and_byte_arrays_stay_bytes(self, tmp_path):
        path = str(tmp_path / 'arrays.h5')
        save_dict_to_hdf5({'names': np.array(['a', 'µ'], dtype=object),
                           'codes': np.array([b'ab', b'c']),
                           'code': np.bytes_(b'fixed')}, path)

        loaded = load_dict_from_hdf5(path)

        assert loaded['names'].tolist() == ['a', 'µ']
        assert loaded['codes'].tolist() == [b'ab', b'c']
        assert type(loaded['code']) is np.bytes_ and loaded['code'] == b'fixed'

    def test_empty_dicts_round_trip_as_empty_groups(self, tmp_path):
        path = str(tmp_path / 'empty.h5')
        save_dict_to_hdf5({'empty': {}, 'outer': {'inner': {}}}, path)

        assert load_dict_from_hdf5(path) == {'empty': {}, 'outer': {'inner': {}}}


def _results_model(model, method, with_rates):
    if model == 'column':
        lab = Column(length=1, dx=0.1, tend=0.05, dt=0.01, ode_method=method)
        lab.add_species(1, 'A', 1e-2, 1.0, 1.0, 'dirichlet', 0, 'flux')
    else:
        lab = Batch(tend=0.05, dt=0.01, ode_method=method)
        lab.add_species('A', 1.0)
    if with_rates:
        lab.constants['k'] = 2.0
        lab.rates['R'] = 'k * A'
        lab.dcdt['A'] = '-R'
    return lab


class TestLabResultsFile:
    """save_results_in_hdf5 writes one layout with and without rates."""

    @pytest.mark.parametrize('with_rates', [False, True],
                             ids=['rate_free', 'with_rates'])
    @pytest.mark.parametrize('model', ['column', 'batch'])
    @pytest.mark.parametrize('method', METHODS)
    def test_save_results_round_trip(self, tmp_path, method, model, with_rates):
        lab = _results_model(model, method, with_rates)
        lab.solve(verbose=False)
        path = str(tmp_path / 'results.h5')

        lab.save_results_in_hdf5(path)
        loaded = load_dict_from_hdf5(path)

        assert set(loaded) == {'time', 'concentrations', 'estimated_rates',
                               'rates', 'parameters'}
        assert_array_equal(loaded['time'], lab.time)
        assert list(loaded['concentrations']) == ['A']
        assert_array_equal(loaded['concentrations']['A'],
                           lab.species['A']['concentration'])
        assert loaded['rates'] == dict(lab.rates)
        assert loaded['parameters'] == {name: str(value)
                                        for name, value in lab.constants.items()}
        assert list(loaded['estimated_rates']) == list(lab.rates)
        for name in lab.rates:
            assert_allclose(loaded['estimated_rates'][name],
                            2.0 * loaded['concentrations']['A'],
                            rtol=1e-12, atol=0)

    @pytest.mark.parametrize('model', ['column', 'batch'])
    @pytest.mark.parametrize('method', METHODS)
    def test_model_solves_again_after_saving(self, tmp_path, method, model):
        lab = _results_model(model, method, with_rates=True)
        lab.solve(verbose=False)
        first_run = lab.species['A']['concentration'].copy()
        lab.save_results_in_hdf5(str(tmp_path / 'first.h5'))

        lab.solve(verbose=False)
        lab.save_results_in_hdf5(str(tmp_path / 'second.h5'))

        assert_array_equal(lab.species['A']['concentration'], first_run)
        first = load_dict_from_hdf5(str(tmp_path / 'first.h5'))
        second = load_dict_from_hdf5(str(tmp_path / 'second.h5'))
        assert_array_equal(second['estimated_rates']['R'],
                           first['estimated_rates']['R'])


@pytest.mark.parametrize('declaration', [
    None,
    {'time': np.str_('d')},
    {'length': 'cm', 'time': 'yr', 'concentration': 'µmol/L'},
])
def test_saved_result_units_are_root_attributes_separate_from_datasets(temp_hdf5_file, declaration):
    model = Column(1, .5, .5, .25, units=declaration)
    model.add_species('A', theta=1, init_conc=2, mobile=False)
    model.rates['R'] = 'k * A'
    model.constants['k'] = .5
    model.dcdt['A'] = '0 * R'
    model.solve(verbose=False)
    model.save_results_in_hdf5(temp_hdf5_file)
    expected_units = declaration or {}

    with h5py.File(temp_hdf5_file, 'r') as handle:
        assert dict(handle.attrs) == {f'units_{key}': unit for key, unit in expected_units.items()}
        assert all(isinstance(value, str) for value in handle.attrs.values())
        assert not handle['concentrations/A'].attrs
    loaded_units = load_units_from_hdf5(temp_hdf5_file)
    assert list(loaded_units.items()) == list(expected_units.items())
    assert Column(1, .5, .5, .25, units=loaded_units).units == expected_units
    loaded = load_dict_from_hdf5(temp_hdf5_file)
    assert loaded.keys() == {'time', 'concentrations', 'estimated_rates', 'rates', 'parameters'}
    assert_array_equal(loaded['time'], [0., .25, .5])
    assert_array_equal(loaded['concentrations']['A'], np.full((3, 3), 2.))
    assert_array_equal(loaded['estimated_rates']['R'], np.ones((3, 3)))
    assert loaded['rates'] == {'R': 'k * A'}
    assert loaded['parameters'] == {'k': '0.5'}


def test_load_units_decodes_utf8_bytes_and_ignores_other_attrs(temp_hdf5_file):
    with h5py.File(temp_hdf5_file, 'w') as handle:
        handle.attrs['units_concentration'] = np.bytes_('µmol/L'.encode('utf-8'))
        handle.attrs['units_mass'] = 'kg'
        handle.attrs['title'] = 'External model'
    assert load_units_from_hdf5(temp_hdf5_file) == {'concentration': 'µmol/L'}
