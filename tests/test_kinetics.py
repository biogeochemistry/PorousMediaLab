"""Exact rate expression strings and invalid input handling."""

from fractions import Fraction

import pytest

from porousmedialab.kinetics import inhibition, monod


@pytest.mark.parametrize('half_sat,text', [('Km_O2', 'Km_O2'), (0.02, '0.02'), (2, '2.0'),
                                            (Fraction(1, 4), '0.25')])
def test_kinetics_returns_exact_factor(half_sat, text):
    assert monod('O2', half_sat) == f'O2 / ({text} + O2)'
    assert inhibition('O2', half_sat) == f'{text} / ({text} + O2)'


@pytest.mark.parametrize('builder', (monod, inhibition))
@pytest.mark.parametrize('species,half_sat,argument', [
    (3, 'K', 'species'), ('O2 ', 'K', 'species'), ('for', 'K', 'species'),
    ('O2', '', 'half_sat'), ('O2', 'K + O2', 'half_sat'), ('O2', 'class', 'half_sat'),
    ('O2', -1, 'half_sat'), ('O2', 0, 'half_sat'), ('O2', True, 'half_sat'),
    ('O2', float('inf'), 'half_sat'), ('O2', float('nan'), 'half_sat'),
    ('O2', None, 'half_sat'), ('O2', 1j, 'half_sat'), ('O2', 10**400, 'half_sat'),
])
def test_kinetics_rejects_invalid_factors(builder, species, half_sat, argument):
    with pytest.raises(ValueError, match=argument):
        builder(species, half_sat)
