"""Profile replacements in history-mode batches and columns."""

import numpy as np
from numpy.testing import assert_array_equal
import pytest

from porousmedialab import Batch, Column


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


@pytest.mark.parametrize('kind', ['batch', 'immobile', 'mobile'])
@pytest.mark.parametrize('case', ['shape', 'name', 'index'])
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
    else:
        args = ('A', len(model.time), np.full(model.N, 4.0))
        error = IndexError

    with pytest.raises(error):
        model.change_concentration_profile(*args)
    assert tuple(model.profiles) == tuple(model.species) == names
    assert model.profiles['A'] is profile
    assert_array_equal(species.concentration, history)
    assert species.get('B') is rhs
