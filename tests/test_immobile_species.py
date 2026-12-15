"""API and numerical contracts for immobile column species."""

import json
from pathlib import Path
import re
import warnings

import numpy as np
import pytest

from porousmedialab import Column
from porousmedialab.desolver import InvalidBoundaryConditionError
from tests.test_column_water_flow import _flow
from tests.test_streaming_step import H, METHODS, assert_bits, assert_closure


BOUNDARIES = dict(bc_top_value=0, bc_top_type='flux', bc_bot_value=0, bc_bot_type='flux')
NO_BOUNDARIES = dict.fromkeys(BOUNDARIES)
DIFFUSION_ERROR = 'Diffusion coefficient must be a positive finite real scalar or a length-N array (N=9)'
IMMOBILE_DIFFUSION = "Immobile species 'S' takes no diffusion coefficient (mobile=False); omit D"
IMMOBILE_VELOCITY = "Immobile species 'S' takes no velocity (mobile=False); omit w"
IMMOBILE_BOUNDARY = "Immobile species 'S' takes no boundary conditions (mobile=False); omit "
MISSING_TRANSPORT = "add_species() missing required argument(s) for mobile species 'S': "
ZERO_DIFFUSION = ("Diffusion coefficient must be positive and finite, got 0 for mobile species 'S'. "
                  "Declare an immobile species with add_species(..., mobile=False) and omit D, w and boundary conditions")


def make_column(**kwargs):
    return Column(1, .125, 20 * H, H, w=.01, negative_policy='raise', **kwargs)


@pytest.mark.parametrize('positional, fields', [
    ((), dict(init_conc=1.0, mobile=False)),
    ((0, 1.0), dict(mobile=False)),
    ((), dict(init_conc=1.0, mobile=np.bool_(False), D=None, w=False,
              int_transport=0, **NO_BOUNDARIES)),
    ((), dict(init_conc=1.0, mobile=False, D=np.zeros(9), w=[0] * 9)),
])
def test_t1_immobile_declaration(positional, fields):
    col = make_column()
    col.add_species(.2, 'S', *positional, **fields)
    sp = col.species['S']
    assert sp.int_transport is False
    assert sp.D == sp.w == 0.0
    assert all(sp[field] is None for field in BOUNDARIES)
    assert not {'AL', 'AR', 'AL_lu', 'B'}.intersection(sp)
    assert col.dcdt['S'] == '0'
    col.solve(verbose=False)
    np.testing.assert_array_equal(sp.concentration, 1.0)
    np.testing.assert_array_equal(col.estimate_flux_at_top('S'), 0.0)
    np.testing.assert_array_equal(col.estimate_flux_at_bottom('S'), 0.0)


def add_reacting_species(col, add_sink):
    col.add_species(.75, 'A', .02, 2 - col.x, 2, 'dirichlet', 0, 'flux',
                    mobile=np.bool_(True), int_transport=1)
    add_sink(.25, 'S', 0.0)
    col.rates['uptake'] = '0.05*A/(0.1+A)'
    col.dcdt['A'] = '-uptake'
    col.dcdt['S'] = '3*uptake'


def reacting_history(method, splitting, *, legacy):
    col = make_column(ode_method=method, splitting=splitting)

    def add_sink(theta, name, initial):
        if legacy:
            col.add_species(theta, name, 0, initial, 0, 'flux', 0, 'flux', int_transport=False)
        else:
            col.add_species(theta, name, init_conc=initial, mobile=False)

    add_reacting_species(col, add_sink)
    add_sink(.25, 'G', .25)
    col.add_partition_equilibrium('A', 'G', .5)
    col.solve(verbose=False)
    return col


@pytest.mark.parametrize('method', METHODS)
@pytest.mark.parametrize('splitting', ['lie', 'strang'])
def test_t2_reacting_history_matches_legacy_bits(method, splitting):
    current = reacting_history(method, splitting, legacy=False)
    legacy = reacting_history(method, splitting, legacy=True)
    for name in current.species:
        for field in ('concentration', 'rates'):
            assert_bits(current.species[name][field], legacy.species[name][field])
        assert_bits(current.boundary_flux(name), legacy.boundary_flux(name))
        assert_bits(current.inventory(name), legacy.inventory(name))
    assert_bits(current.estimated_rates, legacy.estimated_rates)
    assert_bits(current.clamp_count, legacy.clamp_count)
    assert_bits(current.reaction_solver_stats, legacy.reaction_solver_stats)


@pytest.mark.parametrize('name, fields, message', [
    ('invalid name', dict(mobile='no', D=1), "Invalid species name: 'invalid name'"),
    ('S', dict(mobile=1), 'mobile must be True, False or None, got 1'),
    ('S', dict(mobile='no', D=1), "mobile must be True, False or None, got 'no'"),
    ('S', dict(mobile=False, int_transport=1, D=1), 'mobile=False contradicts int_transport=True'),
    ('S', dict(mobile=True, int_transport=None), 'mobile=True contradicts int_transport=False'),
    ('S', dict(D=.1, w=.1, **BOUNDARIES), IMMOBILE_DIFFUSION),
    ('S', dict(D=[0.] * 8 + [1.]), IMMOBILE_DIFFUSION),
    ('S', dict(D=np.zeros(8)), DIFFUSION_ERROR),
    ('S', dict(D=False), IMMOBILE_DIFFUSION),
    ('S', dict(D=0j), IMMOBILE_DIFFUSION),
    ('S', dict(w=.1, **BOUNDARIES), IMMOBILE_VELOCITY),
    ('S', dict(w=[0.] * 8 + [1.]), IMMOBILE_VELOCITY),
    ('S', dict(w=np.zeros(8)), IMMOBILE_VELOCITY),
    ('S', dict(w=True), IMMOBILE_VELOCITY),
    ('S', dict(**BOUNDARIES, negative_policy='bad'), IMMOBILE_BOUNDARY + ', '.join(BOUNDARIES)),
    *(('S', {field: value}, IMMOBILE_BOUNDARY + field) for field, value in BOUNDARIES.items()),
])
def test_t3_rejects_invalid_immobile_declaration_atomically(name, fields, message):
    col = make_column(streaming=True)
    original = col.get_state()
    with pytest.raises(ValueError, match=f'^{re.escape(message)}$'):
        col.add_species(.2, name, init_conc=1, **{'mobile': False, **fields})
    assert not col.species and not col.profiles and not col.dcdt
    assert_bits(col.get_state(), original)


@pytest.mark.parametrize('fields, missing', [
    (dict(init_conc=1, D=.02), ', '.join(BOUNDARIES)),
    (dict(init_conc=1, **BOUNDARIES), 'D'),
    (dict(init_conc=1), 'D, ' + ', '.join(BOUNDARIES)),
])
def test_t3_omitted_transport_fields_are_required(fields, missing):
    col = make_column()
    message = MISSING_TRANSPORT + missing + '. Declare an immobile species with mobile=False'
    with pytest.raises(TypeError, match=f'^{re.escape(message)}$'):
        col.add_species(.2, 'S', mobile=True, **fields)
    assert not col.species and not col.profiles and not col.dcdt


@pytest.mark.parametrize('mobile', [None, False, True])
def test_t3_init_conc_is_required(mobile):
    col = make_column()
    with pytest.raises(TypeError, match=r"^add_species\(\) missing required argument: 'init_conc'$"):
        col.add_species(.2, 'S', mobile=mobile)
    assert not col.species and not col.profiles and not col.dcdt


@pytest.mark.parametrize('D, message', [
    (0, ZERO_DIFFUSION), (-0.0, ZERO_DIFFUSION), (np.zeros(9), ZERO_DIFFUSION),
    (None, DIFFUSION_ERROR), (np.zeros(8), DIFFUSION_ERROR),
    (-.1, DIFFUSION_ERROR), (np.nan, DIFFUSION_ERROR),
])
def test_t3_zero_diffusion_hint_preserves_other_diffusion_errors(D, message):
    col = make_column()
    with pytest.raises(ValueError, match=f'^{re.escape(message)}$'):
        col.add_species(.2, 'S', D, 1, **BOUNDARIES)
    assert not col.species and not col.profiles and not col.dcdt


def test_t3_explicit_none_boundary_reaches_existing_validation():
    col = make_column()
    with pytest.raises(InvalidBoundaryConditionError, match='None'):
        col.add_species(.2, 'S', .02, 1, 0, None, 0, 'flux')
    assert not col.species and not col.profiles and not col.dcdt


@pytest.mark.parametrize('alias', [False, 0, None])
@pytest.mark.parametrize('streaming', [False, True])
def test_t3_boundary_updates_respect_explicit_declaration(alias, streaming):
    col = make_column(streaming=streaming)
    col.add_species(.2, 'S', init_conc=1, mobile=False)
    col.add_species(.2, 'Legacy', 2, 1, 0, 'flux', 0, 'flux', w=.05, int_transport=alias)
    with pytest.raises(ValueError, match=r"^Species 'S' is immobile \(mobile=False\) and takes no boundary conditions$"):
        col.change_boundary_conditions('S', 0, -1, 'dirichlet', 0, 'flux')
    assert all(col.S[field] is None for field in BOUNDARIES)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        col.change_boundary_conditions('Legacy', 0, 2, 'Dirichlet', 0, 'flux')
    assert col.Legacy.bc_top_value == 2
    assert col.Legacy.bc_top_type == 'dirichlet'
    assert col.Legacy.D == 2 and col.Legacy.w == .05
    assert col.Legacy.int_transport is alias


@pytest.mark.parametrize('name', ['S', 'Legacy'])
def test_t3_transport_updates_reject_immobile_species(name):
    col = make_column()
    col.add_species(.2, 'S', init_conc=1, mobile=False)
    col.add_species(.2, 'Legacy', 0, 1, **NO_BOUNDARIES, int_transport=False)
    message = rf"^Species '{name}' has int_transport=False \(immobile, mobile=False\)$"
    with pytest.raises(ValueError, match=message):
        col.update_diffusion(name, .02)
    with pytest.raises(ValueError, match=message):
        col.set_water_flow(_flow(col, 0), species=name)
    assert col.species[name].D == 0
    assert col.water_flow is None


class FreezeThawWithTinyDiffusion(Column):
    def add_species(self, *args, mobile=None, **kwargs):
        if mobile is False:
            kwargs.update(D=1e-18, **BOUNDARIES)
            mobile = None
        return super().add_species(*args, mobile=mobile, **kwargs)


def run_freeze_thaw(column_type):
    path = Path(__file__).resolve().parent / 'fixtures' / 'legacy_examples' / 'Column - Freeze-Thaw.ipynb'
    notebook = json.loads(path.read_text(encoding='utf-8'))
    code_cells = (''.join(cell['source']) for cell in notebook['cells'] if cell['cell_type'] == 'code')
    next(code_cells)  # Replace the notebook's plotting imports and IPython magic.
    namespace = dict(np=np, Column=column_type)
    for source in code_cells:
        exec(compile(source, str(path), 'exec'), namespace)
        if 'ftc.solve(' in source:
            assert namespace['ftc'].time.size - 1 == 740
            return namespace['ftc']
    pytest.fail('Freeze-Thaw simulation cell was not found')


def test_t4_freeze_thaw_profiles_change_only_at_roundoff():
    actual = run_freeze_thaw(Column)
    legacy = run_freeze_thaw(FreezeThawWithTinyDiffusion)
    for name in ('OM', 'FeOH3'):
        assert actual.species[name].int_transport is False
        assert legacy.species[name].D == 1e-18
    for name, sp in legacy.species.items():
        reference = sp.concentration
        delta = np.max(np.abs(actual.species[name].concentration - reference))
        assert delta <= 1e-12 * np.max(np.abs(reference)), name


def streaming_accumulators(splitting):
    col = make_column(streaming=True, ode_method='rk4', splitting=splitting)
    col.add_species(.75, 'A', .02, 2 - col.x, 2, 'dirichlet', 0, 'flux')
    col.rates['uptake'] = '0.05*A/(0.1+A)'
    col.dcdt['A'] = '-uptake'
    for name, factor in [('N2_sink', 1), ('H2_sink', 2)]:
        col.add_species(.25, name, init_conc=0.0, mobile=False)
        col.dcdt[name] = f'{factor}*uptake'
    return col


@pytest.mark.parametrize('splitting', ['lie', 'strang'])
def test_t5_streaming_accumulators_close_and_replay_checkpoint(splitting):
    col = streaming_accumulators(splitting)
    widths = (H, H / 2, H / 4, H / 8) * 5
    for width in widths[:10]:
        assert_sink_ledger(col.step(width))
    checkpoint = col.get_state()
    restored = streaming_accumulators(splitting)
    restored.set_state(checkpoint)
    assert_bits(restored.get_state(), checkpoint)
    for width in widths[10:]:
        report = col.step(width)
        assert_sink_ledger(report)
        assert_bits(restored.step(width), report)
    assert_bits(restored.get_state(), col.get_state())


def assert_sink_ledger(report):
    assert_closure(report)
    no_transport = ('top_flux', 'top_advective', 'bottom_flux', 'bottom_advective', 'nonlocal_')
    for name in ('N2_sink', 'H2_sink'):
        for field in no_transport:
            assert getattr(report, field)[name] == 0.0
        start, end = report.inventory_start[name], report.inventory_end[name]
        reaction = report.reaction_amounts[name]
        assert reaction > 0
        assert abs(end - start - reaction) <= 1e-12 * max(1, abs(start), abs(end))
    assert abs(sum(report.reaction_amounts.values())) <= 1e-12
