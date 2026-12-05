"""Contracts for declared model units and explicit unit conversion."""

from collections import UserDict
from copy import deepcopy
from fractions import Fraction
import pickle
import re

import numpy as np
import pytest

from porousmedialab import Batch, Column, Fixed, units
from porousmedialab.lab import Lab


COLUMN_UNITS = {'length': 'cm', 'time': 'yr', 'concentration': 'mmol/L'}
BATCH_UNITS = {'time': 'd', 'concentration': 'mM'}


def _column(**kwargs):
    return Column(1, .2, .2, .01, **kwargs)


def _batch(**kwargs):
    return Batch(.2, .01, **kwargs)


@pytest.mark.parametrize('make_model', [_column, _batch, lambda **kwargs: Lab(.2, .01, **kwargs)])
def test_empty_units_preserve_instance_and_pickle(make_model):
    plain = make_model()
    for declaration in (None, {}):
        model = make_model(units=declaration)
        assert not model.units
        assert '_units' not in vars(model)
        assert vars(model).keys() == vars(plain).keys()
        assert pickle.dumps(model) == pickle.dumps(plain)
        assert not pickle.loads(pickle.dumps(model)).units
        assert not deepcopy(model).units


@pytest.mark.parametrize('make_model, declaration', [(_column, COLUMN_UNITS), (_batch, BATCH_UNITS)])
def test_units_are_ordered_read_only_and_survive_copy(make_model, declaration):
    supplied = UserDict(reversed(list(declaration.items())))
    model = make_model(units=supplied)
    supplied['time'] = 's'
    assert list(model.units.items()) == list(declaration.items())
    with pytest.raises(TypeError):
        model.units['time'] = 's'
    with pytest.raises(AttributeError):
        model.units = {}

    for restored in (deepcopy(model), pickle.loads(pickle.dumps(model))):
        assert dict(restored.units) == declaration
        with pytest.raises(TypeError):
            restored.units['time'] = 's'


@pytest.mark.parametrize('unit', [
    'M', 'mM', 'mmol/L', 'mol/m3', 'mg/L', 'g/m3', 'umol/g', 'mol/kg', 'mmol L-1', ' µmol/L ',
])
def test_concentration_declarations_preserve_spelling(unit):
    assert _batch(units={'concentration': unit}).units == {'concentration': unit}


@pytest.mark.parametrize('make_model, declaration, error, message', [
    (_batch, [('time', 'd')], TypeError, "units must be a mapping such as dict(time='yr') or None, got list"),
    (_batch, 'yr', TypeError, "units must be a mapping such as dict(time='yr') or None, got str"),
    (_batch, {'length': 'cm'}, ValueError, "Batch units accept 'time', 'concentration'; got 'length'"),
    (_column, {'mass': 'g'}, ValueError, "Column units accept 'length', 'time', 'concentration'; got 'mass'"),
    (_batch, {'time': 1}, TypeError, "units['time'] must be a string, got int"),
    (_batch, {'time': None}, TypeError, "units['time'] must be a string, got NoneType"),
    (_batch, {'time': 'yrs'}, ValueError, "Unknown unit 'yrs': cannot read 'yrs'. Known symbols: "),
    (_batch, {'time': 'm'}, ValueError, "units['time'] = 'm' has dimension length; expected time"),
    (_column, {'length': 's'}, ValueError, "units['length'] = 's' has dimension time; expected length"),
    (_batch, {'concentration': 'mmol/m2'}, ValueError,
     "units['concentration'] = 'mmol/m2' has dimension length^-2 amount; "
     "expected length^-3 amount or length^-3 mass or amount mass^-1"),
    (_batch, {'concentration': 'mg/kg'}, ValueError,
     "units['concentration'] = 'mg/kg' has dimension dimensionless; "
     "expected length^-3 amount or length^-3 mass or amount mass^-1"),
])
def test_declaration_errors(make_model, declaration, error, message):
    with pytest.raises(error, match='^' + re.escape(message)):
        make_model(units=declaration)


@pytest.mark.parametrize('make_model, options', [(_column, {'theta': 1, 'mobile': False}), (_batch, {})])
def test_species_named_units_or_convert_remain_in_species(make_model, options):
    model = make_model(units=BATCH_UNITS)
    for name in ('units', 'convert'):
        with pytest.warns(UserWarning, match=f"Species '{name}' shadows a model attribute"):
            model.add_species(name, init_conc=2, **options)
        assert np.all(model.species[name]['concentration'][:, 0] == 2)
    assert model.units == BATCH_UNITS
    assert model.convert(1, 'd', 'h') == 24


# Hand-derived ratios, independent of the conversion table.
@pytest.mark.parametrize('source, target, expected', [
    ('m2/s', 'cm2/yr', 315576000000),
    ('cm2/s', 'cm2/yr', 31557600),
    ('m/s', 'cm/yr', 3155760000),
    ('m/d', 'cm/yr', 36525),
    ('1/s', '1/yr', 31557600),
    ('/s', 'yr-1', 31557600),
    ('s-1', 'd^-1', 86400),
    ('1/yr', '1/d', Fraction(4, 1461)),
    ('mol/L', 'mmol/L', 1000),
    ('M', 'mmol/L', 1000),
    ('uM', 'mmol/L', Fraction(1, 1000)),
    ('nM', 'umol/L', Fraction(1, 1000)),
    ('mol/m3', 'mmol/L', 1),
    ('mmol/m3', 'umol/L', 1),
    ('mmol/cm3', 'mol/L', 1),
    ('umol/cm3', 'mmol/L', 1),
    ('mg/L', 'g/m3', 1),
    ('ug/L', 'mg/L', Fraction(1, 1000)),
    ('g/L', 'mg/L', 1000),
    ('umol/g', 'mmol/kg', 1),
    ('mmol/m2/d', 'umol/cm2/yr', Fraction(1461, 40)),
    ('mmol m-2 d-1', 'mmol/m2/d', 1),
    ('mol/m2/yr', 'mmol/m2/d', Fraction(4000, 1461)),
    ('cm³', 'mL', 1),
    ('µmol/L', 'umol/L', 1),
    ('μM', 'umol/L', 1),
    ('cm²/yr', 'cm2/yr', 1),
    ('m^2 * s^-1', 'm2/s', 1),
    ('m·s⁻¹', 'm/s', 1),
    ('km', 'mm', 10**6),
    ('h', 'min', 60),
    ('hr', 's', 3600),
    ('day', 'h', 24),
    ('a', 'd', Fraction(1461, 4)),
    ('y', 'yr', 1),
])
def test_exact_conversion_factors(source, target, expected):
    source_factor, source_dimension = units._parse(source)
    target_factor, target_dimension = units._parse(target)
    assert source_dimension == target_dimension
    assert source_factor / target_factor == Fraction(expected)


@pytest.mark.parametrize('source, target, factor, max_ulp', [
    ('m2/s', 'cm2/yr', Fraction(315576000000), 0),
    ('uM', 'mmol/L', Fraction(1, 1000), 0),
    ('mmol/m2/d', 'umol/cm2/yr', Fraction(1461, 40), 1),
    ('d', 'yr', Fraction(4, 1461), 1),
])
def test_float64_rounding_and_scalar_array_parity(source, target, factor, max_ulp):
    values = np.random.default_rng(99).uniform(-1e6, 1e6, (40, 50))
    expected = np.array([float(Fraction(value) * factor) for value in values.flat]).reshape(values.shape)
    converted = units.convert(values, source, target)
    np.testing.assert_array_max_ulp(converted, expected, maxulp=max_ulp)
    scalars = [units.convert(value, source, target) for value in values.flat]
    np.testing.assert_array_equal(converted.ravel().view(np.uint64), np.asarray(scalars).view(np.uint64))


def test_conversion_scalar_and_array_types():
    assert units.convert(1e-9, 'm2/s', 'cm2/yr') == 1e-9 * 315576000000.0
    assert units.convert(np.float64(3), 'dm', 'm') == 0.3
    assert units.convert(1, 'd', 'yr') == float(Fraction(4, 1461))
    assert type(units.convert(np.array(3), 'dm', 'm')) is float

    original = np.array([1., -0., np.nan, np.inf, -np.inf])
    expected = np.array([100., -0., np.nan, np.inf, -np.inf])
    converted = units.convert(original, 'm', 'cm')
    assert not np.shares_memory(original, converted)
    assert original[0] == 1.
    np.testing.assert_array_equal(converted.view(np.uint64), expected.view(np.uint64))
    converted_list = units.convert([1, 2], 'm', 'cm')
    assert converted_list.dtype == np.float64
    np.testing.assert_array_equal(converted_list, [100., 200.])


@pytest.mark.parametrize('unit', ['furlong', 'mmol/L*cm', 'mmol/m2 d', 'mol/(m2 s)', '', '1',
                                  'm0', 'm^0', 'm/', 'MM', 'm**s', 'm//s'])
def test_unknown_or_ambiguous_units(unit):
    with pytest.raises(ValueError, match='^' + re.escape(f'Unknown unit {unit!r}:')):
        units.convert(1, unit, 'm')


@pytest.mark.parametrize('source, target', [(None, 'm'), ('m', ['cm']), ({}, 'm')])
def test_non_string_units_have_type_error_before_caching(source, target):
    invalid = target if isinstance(source, str) else source
    with pytest.raises(TypeError, match=f'^A unit must be a string, got {type(invalid).__name__}$'):
        units.convert(1, source, target)


@pytest.mark.parametrize('source, target, message', [
    ('mol/L', 'mg/L', "Cannot convert 'mol/L' (length^-3 amount) to 'mg/L' (length^-3 mass)"),
    ('m2/s', 'cm/yr', "Cannot convert 'm2/s' (length^2 time^-1) to 'cm/yr' (length time^-1)"),
])
def test_explicit_conversion_rejects_dimension_mismatch(source, target, message):
    with pytest.raises(ValueError, match='^' + re.escape(message) + '$'):
        units.convert(1, source, target)


@pytest.mark.parametrize('value, source, expected', [
    (1e-9, 'm2/s', 1e-9 * 315576000000.0),
    (1, 'm/d', 36525.0),
    (2, '1/d', 730.5),
    (5, 'uM', 0.005),
    (1, 'mol/m3', 1.0),
    (1, 'mmol/m2/d', 36.525),
])
def test_column_converts_quantities_to_its_declared_units(value, source, expected):
    assert _column(units=COLUMN_UNITS).convert(value, source) == expected


@pytest.mark.parametrize('make_model, declaration, source, expected', [
    (_column, {'time': 'yr'}, '1/s', 31557600.0),
    (_batch, {'concentration': 'umol/L'}, 'mol/m3', 1000.0),
    (_batch, {'concentration': 'umol/g'}, 'mmol/kg', 1.0),
    (_batch, {'concentration': 'mg/L'}, 'ug/L', 0.001),
])
def test_model_requires_only_units_in_the_target_dimension(make_model, declaration, source, expected):
    assert make_model(units=declaration).convert(1, source) == expected


@pytest.mark.parametrize('make_model, declaration, source, missing', [
    (_column, {'time': 'yr'}, 'm2/s', 'length'),
    (_column, {'time': 'yr'}, 'uM', 'concentration'),
    (_batch, BATCH_UNITS, 'm2/s', 'length'),
    (_batch, {}, 's', 'time'),
])
def test_model_reports_missing_unit(make_model, declaration, source, missing):
    message = (f'Cannot convert {source!r} to model units: no {missing} unit is declared. '
               'Pass to_unit explicitly.')
    with pytest.raises(ValueError, match='^' + re.escape(message) + '$'):
        make_model(units=declaration).convert(1, source)


@pytest.mark.parametrize('declared, source, dimension', [
    ('mmol/L', 'mg/L', 'length^-3 mass'),
    ('umol/g', 'mmol/L', 'length^-3 amount'),
])
def test_model_rejects_different_concentration_basis(declared, source, dimension):
    message = (f'Cannot convert {source!r} ({dimension}) to model units: '
               f'the concentration {declared!r} has a different amount or mass basis')
    with pytest.raises(ValueError, match='^' + re.escape(message) + '$'):
        _batch(units={'concentration': declared}).convert(1, source)


def test_explicit_target_takes_precedence_over_model_units():
    assert _column().convert(1, 'd', 'h') == 24
    assert _column(units=COLUMN_UNITS).convert(1, 'd', 'h') == 24


@pytest.mark.parametrize('kind, method', [('column', 'scipy'), ('column', 'rk4'),
                                          ('column', 'batched_stiff'), ('batch', 'scipy')])
def test_unit_metadata_has_no_numeric_effect(kind, method):
    bare, declared = [_solved_model(kind, method, use_units) for use_units in (False, True)]
    for name, species in bare.species.items():
        actual = declared.species[name]['concentration']
        assert np.array_equal(actual.view(np.uint64), species['concentration'].view(np.uint64))
    assert bare.estimated_rates.keys() == declared.estimated_rates.keys() == {'R'}
    for name, rate in bare.estimated_rates.items():
        assert np.any(rate)
        assert np.array_equal(declared.estimated_rates[name].view(np.uint64), rate.view(np.uint64))


def _solved_model(kind, method, use_units):
    if kind == 'column':
        model = _column(ode_method=method, w=.1, units=COLUMN_UNITS if use_units else None)
        model.add_species('A', theta=.9, init_conc=.5, D=1, top=Fixed(1))
        model.add_species('B', theta=.9, init_conc=0, D=1)
    else:
        model = _batch(ode_method=method, N=3, units=BATCH_UNITS if use_units else None)
        model.add_species('A', init_conc=[1., 2., 3.])
        model.add_species('B', init_conc=0)
    model.rates['R'] = '1.5 * A'
    model.dcdt.update(A='-R', B='R')
    model.solve(verbose=False)
    model.reconstruct_rates()
    return model
