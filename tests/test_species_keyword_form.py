"""Public contracts for column porosity and keyword species declarations."""

from dataclasses import FrozenInstanceError, fields
import pickle
import warnings

import numpy as np
import pytest

import porousmedialab as pml
from porousmedialab import Column, Fixed, Flux, NoFlux, TotalFlux
from porousmedialab.richardsmodel import ColumnWaterFlow


def _column(**options):
    return Column(1, 0.25, 0.1, 0.01, **options)


def _assert_bits(actual, expected):
    a, b = np.asarray(actual), np.asarray(expected)
    assert a.shape == b.shape
    assert a.dtype == b.dtype
    assert a.tobytes() == b.tobytes()


def _assert_species_bits(actual, expected, name):
    a, b = actual.species[name], expected.species[name]
    for key in ('concentration', 'rates', 'theta', 'D', 'w', 'B', 'density'):
        if key in b:
            _assert_bits(a[key], b[key])
    for key in ('AL', 'AR'):
        if key in b:
            for part in ('data', 'indices', 'indptr'):
                _assert_bits(getattr(a[key].tocsr(), part), getattr(b[key].tocsr(), part))
    a_budget, b_budget = actual.boundary_flux(name), expected.boundary_flux(name)
    for field in fields(b_budget):
        _assert_bits(getattr(a_budget, field.name), getattr(b_budget, field.name))


def _assert_rejected(model, error, message, *args, **kwargs):
    with pytest.raises(error) as caught:
        model.add_species(*args, **kwargs)
    assert str(caught.value) == message
    assert not model.species and not model.profiles and not model.dcdt


@pytest.mark.parametrize('provided,expected', [
    (0.8, [0.8] * 5), (1, [1.] * 5),
    (np.array([0.75, 0.875, 0.75, 0.875, 1.]), [0.75, 0.875, 0.75, 0.875, 1.]),
    (lambda x: 0.75 + 0.25 * x, [0.75, 0.8125, 0.875, 0.9375, 1.]),
])
def test_porosity_accepts_scalar_profile_and_callable(provided, expected):
    column = _column(porosity=provided)
    _assert_bits(column.porosity, np.asarray(expected, dtype=np.float64))
    assert not column.porosity.flags.writeable


def test_porosity_owns_its_profile_and_keeps_the_grid_private():
    profile = np.full(5, 0.75)
    calls = []

    def porosity(x):
        calls.append(x.copy())
        x[:] = -1
        return profile

    column = _column(porosity=porosity)
    profile[:] = 1
    column.add_species('A', D=1, init_conc=0)
    _assert_bits(calls, [np.linspace(0, 1, 5)])
    _assert_bits(column.x, np.linspace(0, 1, 5))
    _assert_bits(column.A.theta, np.full(5, 0.75))
    column.A.theta[:] = 0.5
    _assert_bits(column.porosity, np.full(5, 0.75))


@pytest.mark.parametrize('provided', [
    0, -0.1, 1.2, np.nan, np.inf, True, 0.8 + 0j, '0.8',
    np.array(0.8, dtype=object), [0.8], [[0.8] * 5], [[0.5], [0.7, 0.8]],
    lambda x: np.full(x.size - 1, 0.8),
])
def test_bad_porosity_has_a_consistent_error(provided):
    with pytest.raises(ValueError) as caught:
        _column(porosity=provided)
    assert str(caught.value) == ("porosity must be a real scalar or a length-N array (N=5) with values "
                                 "in (0, 1], or a callable f(x) that returns one")


def test_porosity_survives_pickle_and_legacy_state():
    column = _column(porosity=0.8)
    with pytest.raises(AttributeError):
        column.porosity = 0.75
    restored = pickle.loads(pickle.dumps(column))
    _assert_bits(restored.porosity, np.full(5, 0.8))
    with pytest.raises(ValueError, match='read-only'):
        restored.porosity[0] = 0.75
    assert _column().porosity is None
    state = {key: value for key, value in column.__getstate__().items() if key != '_porosity'}
    old = Column.__new__(Column)
    old.__setstate__(state)
    assert old.porosity is None
    old.add_species(0.8, 'A', 1, 0, 0, 'flux', 0, 'flux')
    _assert_bits(old.A.theta, np.full(5, 0.8))


@pytest.mark.parametrize('condition,kind,value,representation', [
    (Fixed(0.231), 'dirichlet', 0.231, 'Fixed(0.231)'),
    (Flux(2), 'flux', 2, 'Flux(2)'),
    (TotalFlux(3), 'total_flux', 3, 'TotalFlux(3)'),
    (NoFlux(), 'flux', 0.0, 'NoFlux()'),
])
def test_boundary_value_objects(condition, kind, value, representation):
    cls = type(condition)
    assert getattr(pml.boundary, cls.__name__) is cls
    assert cls.__name__ in pml.__all__
    assert condition.kind == kind
    assert condition.value == value
    assert repr(condition) == representation
    equivalent = cls() if cls is NoFlux else cls(float(value))
    assert condition == equivalent and hash(condition) == hash(equivalent)
    assert condition != object()
    with pytest.raises(FrozenInstanceError):
        condition.value = 4
    assert NoFlux() != Flux(0)


@pytest.mark.parametrize('cls', [Fixed, Flux, TotalFlux])
@pytest.mark.parametrize('value,error,message', [
    ('x', TypeError, 'Boundary value for {label} must be a finite real number'),
    (True, TypeError, 'Boundary value for {label} must be a finite real number'),
    ([1, 2], TypeError, 'Boundary value for {label} must be a finite real number'),
    (np.inf, ValueError, 'Boundary value for {label} must be a finite real number'),
    (((0, 0), (1, 2)), ValueError,
     'Boundary table for {label} needs strictly increasing finite times'),
])
def test_boundary_objects_validate_at_construction(cls, value, error, message):
    with pytest.raises(error, match=message.format(label=cls.__name__)):
        cls(value)


@pytest.mark.parametrize('args,kwargs,error_message', [
    (('A', 1), {}, 'add_species() takes the species name as its only positional argument '
                   'when the name comes first; pass the other fields as keywords'),
    ((0.8, 'A', 1, 0, 0, 'flux', 0, 'flux', 0, True, None, 2), {},
     'add_species() takes at most 11 positional arguments (12 given)'),
    (('A',), {'name': 'B'}, "add_species() got multiple values for argument 'name'"),
    ((0.8, 'A'), {'theta': 0.8}, "add_species() got multiple values for argument 'theta'"),
    ((0.8, 'A', 1, 0, 0, 'flux', 0, 'flux', 0), {'w': None},
     "add_species() got multiple values for argument 'w'"),
    ((0.8, 'A', 1, 0, 0, 'flux', 0, 'flux', 0, True, False), {'allow_negative': None},
     "add_species() got multiple values for argument 'allow_negative'"),
    ((), {'D': 1}, "add_species() missing required argument: 'name'"),
])
def test_binding_errors_are_atomic(args, kwargs, error_message):
    _assert_rejected(_column(porosity=0.8), TypeError, error_message, *args, **kwargs)


def test_unknown_side_is_a_python_keyword_error():
    _assert_rejected(_column(), TypeError,
                     "Column.add_species() got an unexpected keyword argument 'bot'",
                     'A', bot=NoFlux())


def test_keyword_forms_and_phase_defaults():
    column = _column(porosity=0.8)
    column.add_species(np.str_('A'), D=1, init_conc=0, top=None)
    column.add_species(name='S', D=1, init_conc=0, phase='solid')
    column.add_species(name='Gas', theta=0.65, D=1, init_conc=0, phase=None)
    for name, phase, theta in (('A', 'aqueous', 0.8), ('S', 'solid', 1 - 0.8), ('Gas', None, 0.65)):
        species = column.species[name]
        assert species.get('phase') == phase
        _assert_bits(species.theta, np.full(5, theta))
        assert (species.bc_top_type, species.bc_bot_type) == ('flux', 'flux')
        assert (species.bc_top_value, species.bc_bot_value) == (0.0, 0.0)
        assert type(species.bc_top_value) is type(species.bc_bot_value) is float


@pytest.mark.parametrize('provided,name,kwargs,message', [
    (None, 'O2', {}, "add_species('O2'): pass theta=, or phase='aqueous' or 'solid' "
                      'with Column(..., porosity=...)'),
    (0.8, 'O2', {'phase': None}, "add_species('O2'): pass theta=, or phase='aqueous' or 'solid' "
                                  'with Column(..., porosity=...)'),
    ([0.8, 0.9, 0.8, 1, 0.8], 'S', {'phase': 'solid'},
     "add_species('S'): phase='solid' needs porosity < 1 at every node"),
    (0.8, 'O2', {'phase': 'gas'}, "phase must be 'aqueous', 'solid' or None, got 'gas'"),
])
def test_theta_inference_errors_are_atomic(provided, name, kwargs, message):
    _assert_rejected(_column(porosity=provided), ValueError, message, name, D=1, init_conc=0, **kwargs)


@pytest.mark.parametrize('provided', [0.8, np.linspace(0.625, 0.875, 5)])
@pytest.mark.parametrize('phase', ['aqueous', 'solid'])
def test_equal_explicit_theta_agrees_in_both_forms(provided, phase):
    theta = provided if phase == 'aqueous' else 1 - provided
    column = _column(porosity=provided)
    column.add_species('A', D=1, init_conc=0, phase=phase)
    column.add_species('B', theta=theta, D=1, init_conc=0, phase=phase)
    column.add_species(theta, 'C', 1, 0, 0, 'flux', 0, 'flux', phase=phase)
    for name in ('B', 'C'):
        _assert_bits(column.species[name].theta, column.A.theta)


@pytest.mark.parametrize('args,kwargs', [
    (('S',), {'theta': 0.2, 'D': 1, 'init_conc': 0}),
    ((0.2, 'S', 1, 0, 0, 'flux', 0, 'flux'), {}),
])
def test_phase_theta_agreement_is_exact(args, kwargs):
    _assert_rejected(
        _column(porosity=0.8), ValueError,
        "add_species('S'): theta conflicts with phase='solid'. The column porosity gives a "
        'different solid volume fraction (max |difference| 5.55e-17). '
        'Omit theta to use the porosity, or omit phase',
        *args, phase='solid', **kwargs,
    )


def test_without_column_porosity_the_phase_still_uses_shared_theta():
    column = _column()
    column.add_species('A', theta=0.75, D=1, init_conc=0, phase='aqueous')
    with pytest.raises(ValueError, match="phase 'aqueous' but its theta differs from 'A'"):
        column.add_species(0.8, 'B', 1, 0, 0, 'flux', 0, 'flux', phase='aqueous')
    assert set(column.species) == {'A'}
    _assert_bits(column.A.theta, np.full(5, 0.75))


@pytest.mark.parametrize('side', ['top', 'bottom'])
@pytest.mark.parametrize('cls', [Fixed, Flux, TotalFlux, NoFlux])
@pytest.mark.parametrize('field', ['bc_top_value', 'bc_top_type', 'bc_bot_value', 'bc_bot_type'])
def test_boundary_styles_conflict_across_sides(side, cls, field):
    condition = NoFlux() if cls is NoFlux else cls(1)
    _assert_rejected(
        _column(porosity=0.8), ValueError,
        f"add_species('O2'): {side}= conflicts with {field}=. Pass boundary objects (top=, bottom=) "
        'or the bc_* fields, not both',
        'O2', D=1, init_conc=0, **{side: condition, field: None},
    )


def test_conflict_precedence_uses_argument_order():
    _assert_rejected(
        _column(), ValueError,
        "add_species('O2'): top= conflicts with bc_top_value=. Pass boundary objects (top=, bottom=) "
        'or the bc_* fields, not both',
        'O2', top=Fixed(1), bottom=NoFlux(), bc_bot_type='flux', bc_top_value=1,
    )


@pytest.mark.parametrize('side,value', [('top', 0.231), ('top', 'flux'), ('bottom', ('dirichlet', 1))])
def test_non_object_boundary_fails_before_theta_inference(side, value):
    _assert_rejected(_column(), TypeError,
                     f"add_species('O2'): {side} must be Fixed, Flux, TotalFlux, NoFlux or Reservoir (top only), "
                     f"got {value!r}",
                     'O2', **{side: value})


def test_invalid_species_name_is_rejected_before_boundary_input():
    _assert_rejected(_column(), ValueError, "Invalid species name: '1A'", '1A', top=0.231)


def test_boundary_defaults_after_binding():
    column = _column(porosity=0.8)
    column.add_species(0.8, 'A', 1, 0, bottom=Fixed(0.5))
    assert (column.A.bc_top_type, column.A.bc_top_value) == ('flux', 0.0)
    assert (column.A.bc_bot_type, column.A.bc_bot_value) == ('dirichlet', 0.5)
    _assert_rejected(
        _column(porosity=0.8), TypeError,
        "add_species() missing required argument(s) for mobile species 'B': bc_bot_value, bc_bot_type. "
        'Declare an immobile species with mobile=False',
        'B', D=1, init_conc=0, bc_top_value=1, bc_top_type='dirichlet',
    )


def test_mobile_and_legacy_transport_flags():
    column = _column(porosity=0.8)
    column.add_species('Sink', init_conc=0, mobile=False)
    assert not column.Sink.int_transport
    assert (column.Sink.bc_top_type, column.Sink.bc_top_value,
            column.Sink.bc_bot_type, column.Sink.bc_bot_value) == (None,) * 4
    column.add_species('Tracer', D=1, init_conc=0, int_transport=False)
    assert not column.Tracer.int_transport
    _assert_rejected(_column(porosity=0.8), ValueError,
                     "Immobile species 'S' takes no boundary conditions (mobile=False); omit top",
                     'S', init_conc=0, mobile=False, top=NoFlux())
    _assert_rejected(_column(porosity=0.8), TypeError,
                     "add_species() missing required argument(s) for mobile species 'A': D. "
                     'Declare an immobile species with mobile=False',
                     'A', init_conc=0)


@pytest.mark.parametrize('side', ['top', 'bottom'])
@pytest.mark.parametrize('flux', [2.0, -2.0])
def test_diffusive_flux_is_positive_inward_at_both_ends(side, flux):
    column = Column(2, 0.05, 0.5, 0.01, porosity=0.8, time_weight=1)
    column.add_species('A', D=1, init_conc=3, **{side: Flux(flux)})
    column.solve(verbose=False)
    change = column.inventory('A', -1) - column.inventory('A', 0)
    assert change == pytest.approx(flux * 0.5, rel=1e-12)


@pytest.mark.parametrize('side,w,node', [('top', 0.5, -1), ('bottom', -0.5, 0)])
def test_total_flux_inlet_reaches_the_advective_feed_concentration(side, w, node):
    column = Column(2, 0.05, 40, 0.05, w=w, porosity=0.8, time_weight=1)
    column.add_species('A', D=1, init_conc=0, **{side: TotalFlux(1.5)})
    column.solve(verbose=False)
    assert column.A.concentration[node, -1] == pytest.approx(1.5 / (0.8 * abs(w)), rel=1e-4)


def test_closed_total_flux_conserves_inventory_under_advection():
    column = Column(2, 0.05, 2, 0.01, w=0.3, porosity=0.8)
    column.add_species('A', D=1, init_conc=1, top=TotalFlux(0), bottom=TotalFlux(0))
    column.solve(verbose=False)
    change = column.inventory('A', -1) - column.inventory('A', 0)
    assert abs(change) < 1e-14


def test_fixed_boundaries_reach_the_linear_profile():
    column = Column(2, 0.05, 20, 0.05, porosity=0.8, time_weight=1)
    column.add_species('A', D=1, init_conc=0, top=Fixed(1), bottom=Fixed(0))
    column.solve(verbose=False)
    np.testing.assert_allclose(column.A.concentration[:, -1], 1 - column.x / 2, rtol=0, atol=1e-12)


def _advance_pair(models, streaming):
    if not streaming:
        for column in models:
            column.solve(verbose=False)
        return
    for _ in range(10):
        actual, expected = (column.step(0.01) for column in models)
        for key in ('top_flux', 'bottom_flux', 'top_advective', 'bottom_advective'):
            _assert_bits(getattr(actual, key)['A'], getattr(expected, key)['A'])


@pytest.mark.parametrize('streaming', [False, True])
@pytest.mark.parametrize('splitting', ['lie', 'strang'])
@pytest.mark.parametrize('time_weight', [0.5, 1.0])
@pytest.mark.parametrize('advection', ['central', 'upwind'])
@pytest.mark.parametrize('side', ['top', 'bottom'])
@pytest.mark.parametrize('condition,value,kind', [
    (Fixed(0.7), 0.7, 'constant'), (Flux(0.2), 0.2, 'neumann'),
    (TotalFlux(0.2), 0.2, 'danckwerts'), (NoFlux(), 0, 'flux'),
])
def test_boundary_objects_match_legacy_transport_bits(
    condition, value, kind, side, advection, time_weight, splitting, streaming,
):
    options = dict(streaming=streaming, splitting=splitting, w=0.15)
    actual, expected = _column(porosity=0.8, **options), _column(**options)
    scheme = dict(time_weight=time_weight, advection=advection)
    actual.add_species('A', D=0.6, init_conc=0.3, **{side: condition}, **scheme)
    pairs = (value, kind, 0, 'flux') if side == 'top' else (0, 'flux', value, kind)
    expected.add_species(0.8, 'A', 0.6, 0.3, *pairs, **scheme)
    _advance_pair((actual, expected), streaming)
    _assert_species_bits(actual, expected, 'A')


def _ramp(t):
    return 1 + t


_TABLE = ((0, 0.04, 0.1), (0.2, 0.5, 0.3))


@pytest.mark.parametrize('streaming', [False, True])
@pytest.mark.parametrize('condition,value,kind', [
    (Fixed(_ramp), _ramp, 'dirichlet'), (Flux(_TABLE), _TABLE, 'flux'),
    (TotalFlux(_ramp), _ramp, 'total_flux'),
])
def test_boundary_objects_preserve_time_dependent_sources(condition, value, kind, streaming):
    options = dict(streaming=streaming, w=0.15)
    actual, expected = _column(porosity=0.8, **options), _column(**options)
    actual.add_species('A', D=0.6, init_conc=0.3, top=condition)
    expected.add_species(0.8, 'A', 0.6, 0.3, value, kind, 0, 'flux')
    _advance_pair((actual, expected), streaming)
    _assert_species_bits(actual, expected, 'A')


def test_object_table_coverage_is_still_checked_at_registration():
    table = ((0, 0.05), (1, 2))
    message = "Boundary table for 'A' top covers [0.0, 0.05] and cannot be evaluated at t=0.1"
    _assert_rejected(_column(porosity=0.8), ValueError, message, 'A', D=1, init_conc=0, top=Fixed(table))
    _assert_rejected(_column(), ValueError, message, 0.8, 'A', 1, 0, table, 'dirichlet', 0, 'flux')


@pytest.mark.parametrize('streaming', [False, True])
def test_set_boundary_objects_match_tuples_and_keep_an_omitted_side(streaming):
    actual, expected = (_column(porosity=0.8, streaming=streaming) for _ in range(2))
    for model in (actual, expected):
        model.add_species('A', D=0.6, init_conc=0.3)
        if streaming:
            model.step(0.01)
    actual.set_boundary('A', top=Fixed(2), bottom=TotalFlux(0.5))
    expected.set_boundary('A', top=('dirichlet', 2), bottom=('total_flux', 0.5))
    if streaming:
        for model in (actual, expected):
            model.step(0.01)
    actual.set_boundary('A', top=Fixed(1), bottom=None)
    expected.set_boundary('A', top=('dirichlet', 1))
    _advance_pair((actual, expected), streaming)
    assert actual.A.bc_bot_type == 'total_flux'
    assert actual.A.bc_bot_value == 0.5
    _assert_species_bits(actual, expected, 'A')


@pytest.mark.parametrize('value', [-1, lambda t: -1])
def test_object_boundaries_obey_the_negative_policy(value):
    column, reference = (_column(porosity=0.8, negative_policy='raise') for _ in range(2))
    with pytest.raises(pml.NegativeConcentrationError) as actual:
        column.add_species('A', D=1, init_conc=0, top=Fixed(value))
        column.solve(verbose=False)
    with pytest.raises(pml.NegativeConcentrationError) as legacy:
        reference.add_species(0.8, 'A', 1, 0, value, 'dirichlet', 0, 'flux')
        reference.solve(verbose=False)
    assert str(actual.value) == str(legacy.value)
    expected_species = set() if callable(value) else {'A'}
    assert column.species.keys() == reference.species.keys() == expected_species


def test_nonlocal_exchange_uses_keyword_phase_in_mixed_models():
    column = _column(porosity=0.8)
    column.add_species('A', D=1, init_conc=0.4, top=Fixed(1))
    column.add_species(0.8, 'B', 1, 0.4, 1, 'dirichlet', 0, 'flux')
    column.add_nonlocal_exchange('A', 1.0)
    with pytest.raises(ValueError, match="Species 'B' has no phase; in a model with declared phases"):
        column.add_nonlocal_exchange('B', 1.0)
    assert isinstance(column.check(), pml.NumericalCheck)
    column.solve(verbose=False)
    assert np.any(column.nonlocal_exchange('A') < 0)
    assert isinstance(column.mass_balance(), pml.MassBalance)


def test_keyword_species_bind_to_water_flow_storage():
    column = _column(porosity=0.8)
    column.add_species('A', D=1, init_conc=2)
    faces = np.r_[column.x[0], (column.x[:-1] + column.x[1:]) / 2, column.x[-1]]
    storage = np.full((column.N, column.time.size), 0.6)
    flow = ColumnWaterFlow(column.x, faces, np.diff(faces), column.time, storage, storage,
                           np.zeros((column.N + 1, column.time.size - 1)))
    column.set_water_flow(flow, species='A')
    column.solve(verbose=False)
    np.testing.assert_allclose(column.inventory('A'), 1.2, rtol=1e-14)


def test_no_implicit_warnings_and_one_name_shadow_warning():
    column = _column(porosity=0.8)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        column.add_species(0.8, 'A', 1, 1, 0, 'flux', 0, 'flux')
        column.add_species(name='B', theta=0.8, D=1, init_conc=1,
                           bc_top_value=0, bc_top_type='flux', bc_bot_value=0, bc_bot_type='flux')
        column.add_species('S', init_conc=1, mobile=False)
    with pytest.warns(UserWarning, match="Species 'dx' shadows a model attribute") as recorded:
        column.add_species('dx', D=1, init_conc=1)
    assert len(recorded) == 1


def _example_pair(length, dx, dt, phi, w=0):
    options = dict(length=length, dx=dx, tend=20 * dt, dt=dt, w=w, time_weight=1)
    return Column(**options, porosity=phi), Column(**options)


def _example_mobile(models, name, theta, D, initial, *, phase=None, explicit=False,
                    top=(0, 'flux'), bottom=(0, 'flux'), w=None):
    actual, expected = models
    conditions = {'dirichlet': Fixed, 'constant': Fixed, 'danckwerts': TotalFlux}
    keyword = {}
    if explicit:
        keyword['theta'] = theta
    if phase == 'solid':
        keyword['phase'] = phase
    for side, (value, kind) in (('top', top), ('bottom', bottom)):
        if kind != 'flux':
            keyword[side] = conditions[kind](value)
    actual.add_species(name, D=D, init_conc=initial, w=w, **keyword)
    expected.add_species(theta, name, D, initial, *top, *bottom, w=w, phase=phase)


def _sediment():
    phi = 0.9
    models = _example_pair(1, 0.2, 1e-3, phi, w=0.2)
    solutes = (
        ('O2', 368, 0, 0.231), ('NO3', 359, 0, 1.5e-3), ('Mn2', 220, 2e-3, 2e-3),
        ('Fe2', 127, 0, 0), ('SO4', 189, 15, 28), ('NH4', 363, 22e-3, 22e-3),
        ('CH4', 220, 0, 0), ('TIC', 220, 0, 0), ('TRS', 284, 0, 0),
    )
    solids = (
        ('OM1', 15, 180), ('OM2', 5, 40), ('MnO2', 0, 40), ('FeOH3', 0, 75),
        ('MnCO3', 0, 0), ('FeCO3', 0, 0), ('adsFe', 0, 0), ('adsMn', 0, 0),
        ('adsNH4', 0, 0), ('FeS', 0, 0),
    )
    for name, D, initial, value in solutes:
        _example_mobile(models, name, phi, D, initial, top=(value, 'dirichlet'))
    for name, initial, value in solids:
        _example_mobile(models, name, 1 - phi, 20, initial, phase='solid', top=(value, 'danckwerts'))
    for model in models:
        model.rates['R1'] = 'OM1 * O2'
        model.dcdt.update(OM1='-R1', O2='-R1', TIC='R1')
    return models


def _freeze_thaw():
    phi = 0.8
    models = _example_pair(6, 0.2, 1e-4, phi)
    actual, expected = models
    _example_mobile(models, 'O2', phi, 368, 0, phase='aqueous', top=(0.231, 'dirichlet'))
    _example_mobile(models, 'TIC', phi, 320, 0, phase='aqueous')
    _example_mobile(models, 'Fe2', phi, 127, 0, phase='aqueous')
    for name, initial in (('OM', 15), ('FeOH3', np.where(actual.x > 5, 75, 0))):
        actual.add_species(name, init_conc=initial, mobile=False, phase='solid')
        expected.add_species(1 - phi, name, init_conc=initial, mobile=False, phase='solid')
    _example_mobile(models, 'CO2g', phi, 320, 0, explicit=True)
    _example_mobile(models, 'Temperature', 0.99, 281000, 5, explicit=True, top=(5., 'constant'))
    for model in models:
        model.add_partition_equilibrium('TIC', 'CO2g', 0.2 * 0.83)
        model.rates['R1'] = 'OM * O2 / (0.001 + O2)'
        model.add_rate('R2', 'OM * FeOH3 / (2 + FeOH3) * 0.001 / (0.001 + O2)', per='solid')
        model.add_rate('R8', '1.4e5 * O2 * Fe2', per='aqueous')
        model.dcdt.update(OM='-R1-R2', O2='-R1-R8', FeOH3='-4*R2+R8', Fe2='-R8+4*R2', TIC='R1+R2')
        model.set_boundary('Temperature', top=_ramp)
        model.set_boundary('O2', top=[(0, 'dirichlet', 0.231), (0.001, 'flux', 0)])
    return models


def _calcite_gypsum():
    phi = 0.99
    models = _example_pair(1, 0.2, 0.0025, phi, w=5)
    solutes = (
        ('H2CO3', (0, 'flux')), ('HCO3', (1e-3, 'dirichlet')), ('CO3', (0, 'flux')),
        ('H2SO4', (0, 'flux')), ('HSO4', (0, 'flux')), ('SO4', (1e-6, 'dirichlet')),
    )
    for name, top in solutes:
        _example_mobile(models, name, phi, 50, 1e-7 / phi / 3, phase='aqueous', top=top)
    _example_mobile(models, 'Ca', phi, 50, 1e-9, phase='aqueous', top=(1e-2, 'dirichlet'))
    for name in ('CaCO3', 'CaSO4'):
        _example_mobile(models, name, 1 - phi, 5, 0., phase='solid', w=0.)
    for model in models:
        model.add_acid(['H2CO3', 'HCO3', 'CO3'], pKa=[3.6, 10.32])
        model.add_acid(['H2SO4', 'HSO4', 'SO4'], pKa=[-10, 1.99])
        model.add_ion('Ca', charge=2)
        model.add_rate('R', 'Ca * CO3', per='aqueous')
        model.dcdt.update(CaCO3='R', Ca='-R', CO3='-R')
    return models


def _paper_transport():
    models = _example_pair(1, 0.1, 0.001, 1, w=5)
    _example_mobile(models, 'O2', 1, 5, 0, top=(1, 'dirichlet'), bottom=(0, 'dirichlet'))
    return models


@pytest.mark.parametrize('build', [_sediment, _freeze_thaw, _calcite_gypsum, _paper_transport])
def test_example_declarations_preserve_every_species_after_twenty_steps(build):
    actual, expected = build()
    for model in (actual, expected):
        model.solve(verbose=False)
        assert model.time.size == 21
    assert list(actual.species) == list(expected.species)
    for name in expected.species:
        _assert_species_bits(actual, expected, name)
    if build is _calcite_gypsum:
        _assert_bits(actual.pH.theta, np.ones(actual.N))
        assert not actual.pH.int_transport and actual.pH.get('phase') is None
