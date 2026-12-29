"""Profile replacements in history-mode batches and columns."""

import numpy as np
from numpy.testing import assert_array_equal
import pytest

from porousmedialab import Batch, Column, Fixed


def _model(kind):
    if kind == 'batch':
        model = Batch(0.5, 0.125, 'rk4', N=3)
        model.add_species('A', 1.0)
    else:
        model = Column(0.5, 0.125, 0.5, 0.125, ode_method='rk4')
        if kind == 'immobile':
            model.add_species('A', theta=1.0, init_conc=1.0, mobile=False)
        else:
            model.add_species('A', theta=1.0, D=0.05, init_conc=1.0)
            if kind == 'henry':
                model.add_species('G', theta=1.0, D=0.05, init_conc=1.0)
                model.henry_equilibrium('G', 'A', 1.0)
    model.dcdt['A'] = '2'
    return model


@pytest.mark.parametrize('kind', ['batch', 'immobile'])
@pytest.mark.parametrize('i', [0, 1])
def test_replacement_is_stored_and_used_in_the_next_step(kind, i):
    model = _model(kind)
    if i:
        model.integrate_one_timestep(i)
    new = 4.0 if kind == 'batch' else np.arange(model.N) + 4.0
    expected = np.broadcast_to(new, (model.N,))
    model.change_concentration_profile('A', i, new)

    assert model.profiles['A'].shape == (model.N,)
    assert_array_equal(model.profiles['A'], expected)
    assert_array_equal(model.species['A'].concentration[:, i], expected)
    model.integrate_one_timestep(i + 1)
    assert_array_equal(model.profiles['A'], expected + 0.25)


def test_integer_mobile_profile_matches_float_with_fractional_boundary():
    profiles = []
    for dtype in (int, float):
        model = Column(1.0, 0.25, 0.5, 0.1, ode_method='rk4')
        model.add_species('A', theta=1.0, D=0.1, init_conc=1.0, top=Fixed(0.5))
        model.dcdt['A'] = '-A'
        model.integrate_one_timestep(1)
        model.change_concentration_profile('A', 1, np.array([3, 1, 2, 3, 4], dtype=dtype))

        assert model.profiles['A'][0] == 0.5
        model.integrate_one_timestep(2)
        profiles.append(model.profiles['A'].tobytes())

    assert profiles[0] == profiles[1]


def test_henry_replacement_accepts_real_object_array():
    model = _model('henry')
    model.integrate_one_timestep(1)
    expected = np.arange(model.N, dtype=float) + 2.0
    index = np.int64(1 - len(model.time))

    model.change_concentration_profile('A', index, expected.astype(object))

    assert_array_equal(model.profiles['A'], expected)
    assert_array_equal(model.species['A'].concentration[:, 1], expected)


@pytest.mark.parametrize('kind', ['batch', 'immobile', 'mobile', 'henry'])
@pytest.mark.parametrize('case', ['shape', 'name', 'index', 'slice', 'bool', 'text', 'none', 'none_in_array'])
def test_rejected_replacement_preserves_profile_and_history(kind, case):
    model = _model(kind)
    model.integrate_one_timestep(1)
    species = model.species['A']
    profile = model.profiles['A']
    history = species.concentration.copy()
    rhs = species.get('B')
    names = tuple(model.species)
    if case == 'shape':
        args = ('A', 1, np.ones(model.N + 1))
        error = ValueError
    elif case == 'name':
        args = ('missing', 1, np.full(model.N, 4.0))
        error = KeyError
    elif case == 'index':
        args = ('A', len(model.time), np.full(model.N, 4.0))
        error = IndexError
    elif case in ('slice', 'bool'):
        args = ('A', slice(0, 2) if case == 'slice' else True, 4.0)
        error = TypeError
    else:
        invalid = {'text': 'invalid', 'none': None, 'none_in_array': [None] + [4.0] * (model.N - 1)}
        args = ('A', 1, invalid[case])
        error = TypeError

    with pytest.raises(error):
        model.change_concentration_profile(*args)
    assert tuple(model.profiles) == tuple(model.species) == names
    assert model.profiles['A'] is profile
    assert_array_equal(species.concentration, history)
    assert species.get('B') is rhs
