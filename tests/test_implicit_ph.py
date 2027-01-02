"""Numerical and integration contracts for opt-in implicit reaction pH."""

import hashlib
import pickle
from copy import deepcopy

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

from porousmedialab import Batch, Column, _implicit_ph, _ros3_numba, _ros3_sparse, desolver, phcalc
from porousmedialab import reaction_backend, reaction_lowering, rosenbrock
from porousmedialab.lab import Lab


_ACIDS = {
    'DIC': (('CO2', 'HCO3', 'CO3'), (6.2, 10.1), 0),
    'TNH4': (('NH4', 'NH3'), (9.4,), 1),
    'TH2S': (('H2S', 'HS'), (7.0,), 0),
    'PO4': (('H3PO4', 'H2PO4', 'HPO4', 'PO4_free'), (2.1, 7.3, 12.2), 0),
}
_IONS = {'Ca2': 2, 'Fe2': 2, 'NO3': -1, 'SO4': -2, 'Bg': 1}
_PHASE = {'batch': 'aqueous', 'uniform': 'solid', 'grid': 'solid'}
_DT = 1 / 64


def _model(kind='batch', *, N=4, streaming=True, mode='implicit', **kwargs):
    opts = dict(ode_method='batched_stiff', ph_coupling=mode, streaming=streaming, **kwargs)
    if kind == 'batch':
        return Batch(1 / 8, _DT, N=N, **opts)
    if kind == 'uniform':
        return Column(1, .25, 1 / 8, _DT, porosity=.8, **opts)
    return Column.from_grid([0, .125, .375, .75, 1.0], 1 / 8, _DT, porosity=.8, **opts)


def _species(model, name, value, *, solid=False, mobile=False):
    if isinstance(model, Batch):
        model.add_species(name, value)
    else:
        model.add_species(name=name, D=.005 if mobile else 0,
                          init_conc=value, int_transport=mobile, phase='solid' if solid else 'aqueous')


def _pkas(n, delta=0.0):
    offset = np.linspace(-.04, .04, n)[:, None] + delta
    return {name: np.array(pka) + offset for name, (_, pka, _) in _ACIDS.items()}


def _daily(n, delta=0):
    pka = _pkas(n, delta)
    values = {f'pK_{name}_{k}': values[:, k]
              for name, values in pka.items() for k in range(values.shape[1])}
    return values, pka, np.linspace(14.55, 14.65, n) - delta


def _mls(kind='batch', *, diagnostic=False, **kwargs):
    model = _model(kind, **kwargs)
    depth = np.linspace(0, 1, model.N)
    totals = {
        'DIC': 2.6 + depth, 'TNH4': .3 + .2 * depth, 'TH2S': .03 + .02 * depth,
        'PO4': .15 + .03 * depth, 'Ca2': 1.25 + .6 * depth, 'Fe2': .01 + .01 * depth,
        'NO3': .025 + .01 * depth, 'SO4': .1 + .02 * depth, 'Bg': -.22 + .46 * depth,
    }
    for name, value in totals.items():
        _species(model, name, value, mobile=name == 'DIC')
    _species(model, 'Mineral', .25, solid=True)
    constants, pka, pkw = _daily(model.N)
    model.constants.update(constants, K=2.0, k=1e-4)
    for name, (forms, _, z) in _ACIDS.items():
        model.add_acid(forms, pka[name], charge=z, total=name)
    for name, z in _IONS.items():
        if name != 'Bg':
            model.add_ion(name, z, read_only=True)
    model.species['Bg'].negative_policy = 'allow'
    model.add_background_charge('Bg')
    model.add_water_diagnostics('H3O', 'OH')
    model.set_acid_base_constants(pKw=pkw, conc_to_molar=1e-3)
    model.functions['Hplus'] = '1e-3*H3O'
    model.functions.update({
        f'K_{name}_{k}': f'10.0**(-pK_{name}_{k})'
        for name, values in pka.items() for k in range(values.shape[1])
    })
    model.functions.update(
        CO3_M=('1e-3*CO3' if diagnostic else
               '1e-3*DIC*K_DIC_0*K_DIC_1/(Hplus**2 + K_DIC_0*Hplus + K_DIC_0*K_DIC_1)'),
        H2S_M=('1e-3*H2S' if diagnostic else '1e-3*TH2S*Hplus/(Hplus + K_TH2S_0)'),
        HPO4_M=('1e-3*HPO4' if diagnostic else
                '1e-3*PO4*K_PO4_0*K_PO4_1*Hplus/(Hplus**3 + K_PO4_0*Hplus**2 + '
                'K_PO4_0*K_PO4_1*Hplus + K_PO4_0*K_PO4_1*K_PO4_2)'),
    )
    model.rates.update(
        r_FeS='k * (1e-3*Fe2*H2S_M/(Hplus**2*K))',
        r_carbonate='1e-3*Ca2*CO3_M/K',
        r_phosphate='(1e-3*Ca2)**3*HPO4_M**2/(Hplus**2*K)',
    )
    model.add_rate('r_pH', '0.001*pH*OH', per=_PHASE[kind])
    model.dcdt.update(DIC='-r_carbonate', TH2S='-r_FeS', Fe2='-r_FeS',
                      Ca2='-r_carbonate-3*r_phosphate', PO4='-r_phosphate',
                      Mineral='r_carbonate+r_phosphate+r_FeS+r_pH')
    return model


def _snapshot(model):
    snap = model._reaction_setup_snapshot()
    p = snap._compile_reaction_program(snap._reaction_dcdt())
    y = np.array([snap.profiles[name] for name in snap.species])
    return snap, p, y, snap._reaction_constants()


def _root(model, y):
    st = model._implicit_ph_structure()
    c = model._implicit_ph_bindings
    rows = tuple(y[j] for j, _, _ in st.components)
    with np.errstate(all='ignore'):
        return _implicit_ph.roots(st, rows, tuple(c[k] for k in st.keys), y.shape[1])


def _native(p, y, c):
    low = reaction_lowering.lower(p)
    numba = pytest.importorskip('numba')
    run = reaction_backend._dispatcher(numba, low, False)
    native = run.py_func.__globals__['_rhs_jac']
    params, flags = low.params(c, p.size)
    out = np.empty_like(y)
    jac = np.empty((p.size, y.shape[0], y.shape[0]))
    for i in range(p.size):
        f = np.empty(y.shape[0])
        native(y[:, i].copy(), params[:, i].copy(), flags[:, i].copy(), f, jac[i])
        out[:, i] = f
    return out, jac


@pytest.mark.parametrize('model', [
    Lab(1, .1, ph_coupling='implicit'),
    _model('batch'), _model('uniform'), _model('grid'),
])
def test_t1_constructor_and_read_only_mode(model):
    assert model.ph_coupling == 'implicit'
    with pytest.raises(AttributeError):
        model.ph_coupling = 'operator_split'
    vars(model).pop('_ph_coupling')
    assert pickle.loads(pickle.dumps(model)).ph_coupling == 'operator_split'


def test_t1_validation_at_setup_and_warm_step():
    with pytest.raises(ValueError, match='ph_coupling must be'):
        _model(mode=np.array(['implicit']))
    model = _model()
    model.add_water_diagnostics()
    with pytest.raises(ValueError, match='total-form acid or read-only ion'):
        reaction_backend.prepare(model)
    _species(model, 'Na', 1.)
    model.add_ion('Na', 1)
    with pytest.raises(ValueError, match='total=.*read_only=True'):
        model.step(_DT)
    model = _mls()
    model.dcdt['pH'] = '1'
    with pytest.raises(ValueError, match=r"dcdt\['pH'\] to be zero"):
        model.check()
    model.dcdt.pop('pH')
    model.step(_DT)
    model.ode_method = 'scipy'
    with pytest.raises(ValueError, match="requires ode_method='batched_stiff'"):
        model.step(_DT)
    assert model.step_index == 1
    history = _mls('grid', streaming=False)
    history.integrate_one_timestep(1)
    history.ode_method = 'scipy'
    with pytest.raises(ValueError, match='batched_stiff'):
        history.integrate_one_timestep(2)


@pytest.mark.parametrize('component', ['acid', 'ion', 'background'])
def test_t1_ph_diagnostic_cannot_be_a_charge_input(component):
    model = _model()
    _species(model, 'pH', 1.)
    with pytest.raises(ValueError, match='pH.*diagnostic'):
        if component == 'acid':
            model.add_acid(('HA', 'An'), 7., total='pH')
        elif component == 'ion':
            model.add_ion('pH', 1, read_only=True)
        else:
            model.add_background_charge('pH')


def test_t1_requires_a_nonzero_charge():
    model = _model()
    _species(model, 'Ion0', 1.)
    model.add_ion('Ion0', 0, read_only=True)
    with pytest.raises(ValueError, match='nonzero charge'):
        model.check()
    _species(model, 'Anion', 1.)
    model.add_ion('Anion', -1, read_only=True)
    model.check()


def test_t1_declarative_reaction_cannot_change_ph():
    model = _model()
    _species(model, 'pH', 7.)
    _species(model, 'A', 1.)
    _species(model, 'Ion', 1.)
    model.add_reaction('r1', 'A -> pH', '0.5 * A')
    model.add_ion('Ion', 1, read_only=True)
    with pytest.raises(ValueError, match=r"dcdt\['pH'\] to be zero"):
        model.check()
    with pytest.raises(ValueError, match=r"dcdt\['pH'\] to be zero"):
        model.step(_DT)


@pytest.mark.parametrize('namespace', ['constants', 'functions', 'rates'])
@pytest.mark.parametrize('name', ['pH', '_pml_ph_pKw'])
def test_t1_ion_only_reserves_ph_expression_names(namespace, name):
    model = _model()
    _species(model, 'Ion', 1.)
    model.add_ion('Ion', 1, read_only=True)
    getattr(model, namespace)[name] = 99. if namespace == 'constants' else '99.0'
    with pytest.raises(ValueError, match=f"{name}.*reserved for acid-base diagnostics"):
        model.check()


def _water_solution(components, totals, pkw=14., m=1.):
    names = tuple((j, z, tuple(f'a{j}_{k}' for k in range(len(pka) + 1)) if pka else ())
                  for j, (z, pka) in enumerate(components))
    structure = _implicit_ph.Structure(names, ('H3O', 'OH'))
    size = len(totals[0]) if totals else 1
    beta = [-np.log(10.) * np.cumsum(pk) for _, pk in components if pk]
    params = (pkw, m, *(item for row in beta for item in row))
    with np.errstate(all='ignore'):
        return _implicit_ph.roots(structure, tuple(totals), params, size)


def test_t2_water_signed_ion_and_saturated_acid():
    pure = _water_solution([], [], pkw=15.)
    assert_array_equal(pure[0], [7.5])
    signed = _water_solution([(1., ())], [np.array([-1., 0., 1., -1e5])], m=.001)
    assert_allclose(signed[0], [3., 7., 11., -2.], atol=5e-9, rtol=0)
    # A saturated monoprotic +1 acid is almost neutral. Its tiny charged
    # fraction still controls the root when the hydroxide term is very small.
    saturated = _water_solution([(1., (7.,))], [np.array([1e10])], pkw=40.)
    assert_allclose(saturated[0], [28.5], atol=1e-12, rtol=0)
    assert_allclose(saturated[1] / (-2*np.log(10)*10**(-11.5)), [1.], rtol=1e-12)
    assert saturated[-1].max() <= 20


@pytest.mark.parametrize('backend', ['numpy', 'compiled'])
def test_t2_water_centered_variance_in_ift_slope(backend):
    # The dominant charge is -1, so subtracting the first two raw
    # moments loses the entire variance of the rare -2 state.
    model = _model(N=1)
    _species(model, 'A', 1.)
    _species(model, 'Ion', 1.)
    model.add_acid(('HA', 'An'), 40., charge=-1, total='A')
    model.add_ion('Ion', 1, read_only=True)
    model.set_acid_base_constants(pKw=40.)
    model.dcdt['A'] = 'pH'
    _, program, y, c = _snapshot(model)
    f, j = _native(program, y, c) if backend == 'compiled' else program.rhs_jac(y, c, [0])
    assert_allclose(f[0, 0], 20., rtol=0, atol=1e-12)
    assert_allclose(j[0, 0, 1], 1./(3*np.log(10)*1e-20), rtol=1e-12, atol=0)


def test_t2_buffer_carbonate_and_live_water_symbols():
    total = np.array([1., 2., 4.])
    # At pH = pKa = pKw/2 the water terms cancel and half the monoprotic
    # total is charged. The compensating ion concentration is known exactly.
    buffer = _water_solution([(0., (7.,)), (1., ())], [total, total/2])
    assert_allclose(buffer[0], 7., atol=1e-15, rtol=0.)
    assert_allclose(buffer[3][0], .5, atol=2e-15, rtol=0.)

    # Titrate a carbonate total with sodium. The closed form gives the
    # sodium charge required at each target pH, including water ions.
    target = np.array([5.5, 6.35, 8.3, 10.33, 11.5])
    dic = np.full(target.shape, .001)
    h = 10.**(-target)
    oh = 10.**(target - 14.)
    ka, kb = 10.**(-np.array([6.35, 10.33]))
    carbonate_charge = dic * (ka*h + 2*ka*kb) / (h*h + ka*h + ka*kb)
    sodium = carbonate_charge + oh - h
    titration = _water_solution([(0., (6.35, 10.33)), (1., ())], [dic, sodium])
    assert_allclose(titration[0], target, atol=1e-12, rtol=0.)

    model = _mls()
    model.rates.update(hydrogen='H3O', hydroxide='OH', root_ph='pH')
    snap, p, y, c = _snapshot(model)
    h, oh, root = p.rates(y, c, np.arange(model.N))[-3:]
    assert_allclose(h * model._conc_to_molar, 10.**(-root), rtol=1e-14)
    assert_allclose(oh * model._conc_to_molar, 10.**(root-model._acid_base_pKw), rtol=1e-14)
    pka = _pkas(model.N)['DIC']
    ka, kb = (10.**-pka).T
    h_molar = h * model._conc_to_molar
    denominator = h_molar**2 + ka*h_molar + ka*kb
    weights = np.array([h_molar**2, ka*h_molar, ka*kb]) / denominator
    solved = _root(snap, y)
    assert_allclose(solved[3][0], weights, atol=1e-15, rtol=1e-14)
    assert_allclose([sum(forms) for forms in solved[3][:4]], 1., atol=3e-16, rtol=0)


@pytest.mark.parametrize('backend', ['numpy', 'compiled'])
def test_t2_raw_signed_ion_bypasses_the_kinetic_clip(backend):
    model = _model(N=1)
    _species(model, 'Tracer', 1.)
    _species(model, 'Ion', 1.)
    model.add_ion('Ion', 1, read_only=True)
    model.set_acid_base_constants(conc_to_molar=.001)
    model.dcdt['Tracer'] = 'pH'
    _, p, y, c = _snapshot(model)
    y[1, 0] = -1.
    result = _native(p, y, c)[0] if backend == 'compiled' else p.rhs(y, c, [0])
    assert_allclose(result[0], 3., atol=5e-9, rtol=0.)


@pytest.mark.parametrize('backend', ['numpy', 'compiled'])
@pytest.mark.parametrize('total,ion,pka,pkw,scale', [
    pytest.param(1467762.1817345973, 399563.2778335737, 32.63991003885738,
                 48.143699346600584, .00012479766552464164, id='residual'),
    pytest.param(10., .75, 76., 78., 1., id='slope'),
])
def test_t2_polished_root_and_slope(backend, total, ion, pka, pkw, scale):
    # One buffer exposes residual at the unpolished candidate. The other
    # makes the change in slope after polishing resolvable in binary64.
    model = _model(N=1)
    _species(model, 'A', total)
    _species(model, 'Ion', ion)
    model.add_acid(('HA', 'An'), pka, total='A')
    model.add_ion('Ion', 1, read_only=True)
    model.set_acid_base_constants(pKw=pkw, conc_to_molar=scale)
    model.dcdt['A'] = 'pH'
    _, program, y, c = _snapshot(model)
    f, j = _native(program, y, c) if backend == 'compiled' else program.rhs_jac(y, c, [0])
    root = f[0, 0]
    fraction = 1. / (1. + 10.**(pka - root))
    h, oh = 10.**(-root), 10.**(root - pkw)
    residual = scale * (ion - total*fraction) + (h - oh)
    assert abs(residual) / (scale*(ion+total) + h + oh) < 2e-15
    slope = -np.log(10.) * (h + oh + scale*total*fraction*(1.-fraction))
    assert_allclose(j[0, 0, 1], -scale/slope, rtol=2e-14, atol=0)


@pytest.mark.parametrize('backend', ['numpy', 'compiled'])
@pytest.mark.parametrize('total', [1., 1e-30])
def test_t3_buffer_ift_subfloor_and_no_ph_state_tangent(total, backend):
    model = _model(N=1)
    _species(model, 'A', total)
    _species(model, 'I', .1)
    model.add_acid(('HA', 'An'), 7., total='A')
    model.add_ion('I', 1, read_only=True)
    model.dcdt['A'] = 'pH'
    snap, p, y, c = _snapshot(model)
    f, j = _native(p, y, c) if backend == 'compiled' else p.rhs_jac(y, c, [0])
    x = f[0, 0]
    fraction = 1. / (1. + 10.**(7. - x))
    slope = -np.log(10.)*(10.**-x + 10.**(x-14.) + total*fraction*(1.-fraction))
    assert_allclose(j[0, 0, :2], [fraction/slope, -1./slope], rtol=1e-12)
    ph_row = tuple(snap.species).index('pH')
    assert_array_equal(j[:, ph_row, :], 0.)
    assert_array_equal(j[:, :, ph_row], 0.)


@pytest.mark.parametrize('backend', ['numpy', 'compiled'])
def test_t3_inactive_ph_branch_has_zero_tangent(backend):
    model = _model(N=2)
    _species(model, 'A', 1.)
    _species(model, 'Ion', [0., .02])
    model.add_ion('Ion', 1, read_only=True)
    model.set_acid_base_constants(pKw=620.)
    model.dcdt['A'] = 'where(Ion > 0.01, pH, 5.0)'
    _, program, y, c = _snapshot(model)
    f, j = _native(program, y, c) if backend == 'compiled' else program.rhs_jac(y, c, [0, 1])
    assert f[0, 0] == 5.
    assert_array_equal(j[0], 0.)
    assert_allclose(f[0, 1], 620. + np.log10(.02), atol=1e-12, rtol=0)
    assert_allclose(j[1, 0, 1], 1./(.02*np.log(10.)), rtol=1e-12)


def test_t3_single_form_acid_compiled_parity():
    model = _model(N=1)
    _species(model, 'A', .1)
    model.add_acid(('Single',), [], charge=1, total='A')
    model.dcdt['A'] = 'pH + Single'
    _, program, y, c = _snapshot(model)
    f, j = _native(program, y, c)
    expected_f, expected_j = program.rhs_jac(y, c, [0])
    assert_allclose(f, expected_f, rtol=1e-13, atol=0)
    assert_allclose(j, expected_j, rtol=1e-13, atol=0)


@pytest.mark.parametrize('backend', ['numpy', 'compiled'])
@pytest.mark.parametrize('component', ['ion', 'acid'])
def test_t3_neutral_components_leave_singular_ph_tangent_inactive(backend, component):
    model = _model(N=1, reaction_backend=backend)
    _species(model, 'A', 0.)
    _species(model, 'Tracer', 1.)
    _species(model, 'Neutral', .3)
    model.add_acid(('HA', 'An'), 7., total='A')
    if component == 'ion':
        model.add_ion('Neutral', 0, read_only=True)
    else:
        model.add_acid(('NeutralForm',), [], total='Neutral')
    model.dcdt['Tracer'] = 'sqrt(pH - 7.0)'
    snap, program, y, c = _snapshot(model)
    f, j = _native(program, y, c) if backend == 'compiled' else program.rhs_jac(y, c, [0])
    names = tuple(snap.species)
    assert_array_equal(f[names.index('Tracer')], 0.)
    assert_array_equal(j, 0.)
    stats = model.step(_DT).reaction_solver_stats
    assert stats.last_backend == backend
    assert stats.fallback_calls == 0
    y[names.index('Neutral'), 0] = np.nan
    f = _native(program, y, c)[0] if backend == 'compiled' else program.rhs(y, c, [0])
    assert np.isnan(f).all()


def test_t3_neutral_components_preserve_jacobian_sparsity():
    model = _model(N=1)
    _species(model, 'Ion', 1.)
    model.add_ion('Ion', 1, read_only=True)
    for i in range(20):
        tracer = f'Tracer{i}'
        _species(model, tracer, 1.)
        model.dcdt[tracer] = f'pH - 0.1 * {tracer}'
    _, original, _, _ = _snapshot(model)
    for i in range(20):
        neutral = f'Neutral{i}'
        _species(model, neutral, 1.)
        model.add_ion(neutral, 0, read_only=True)
    _, expanded, _, _ = _snapshot(model)
    assert set(expanded.ir.jac) == set(original.ir.jac)
    assert _ros3_sparse.select(reaction_lowering.lower(expanded).stage_plan)


def test_t4_no_ph_reads_is_bitwise_equal():
    passes = []
    for mode in ('operator_split', 'implicit'):
        model = _model(mode=mode)
        _species(model, 'A', np.linspace(.2, 2., model.N))
        _species(model, 'Bg', .5)
        model.add_acid(('HA', 'An'), 7., total='A')
        model.add_background_charge('Bg')
        model.dcdt['A'] = '-.3*A'
        result = model.step(_DT)
        snap, p, y, c = _snapshot(model)
        passes.append((*p.rhs_jac(y, c, np.arange(model.N)), y, result.reaction_solver_stats))
    for got, want in zip(passes[0][:-1], passes[1][:-1]):
        assert got.tobytes() == want.tobytes()
    assert passes[0][-1] == passes[1][-1]


def test_t4_each_ros3_evaluation_solves_one_charge_balance(monkeypatch):
    model = _single_acid(expression='pH/100')
    original = _implicit_ph.roots
    calls = []

    def spy(structure, rows, params, lanes):
        calls.append(lanes)
        return original(structure, rows, params, lanes)

    monkeypatch.setattr(_implicit_ph, 'roots', spy)
    stats = model.step(_DT).reaction_solver_stats
    assert stats.node_attempts == model.N
    assert calls == [model.N] * 3  # at the start, at the second stage and at the end of the step
    assert stats.rhs_node_evals == sum(calls)


def test_t5_long_acid_subset_and_ignored_ph_state():
    model = _model(N=17)
    _species(model, 'A', np.geomspace(.01, 100, model.N))
    _species(model, 'Bg', np.linspace(-1, 30, model.N))
    model.add_acid(tuple(f'Acid{k}' for k in range(36)), np.linspace(-1., 16., 35), total='A')
    model.add_background_charge('Bg')
    model.add_water_diagnostics()
    model.dcdt['A'] = 'pH + Acid21 + H'
    snap, p, y, c = _snapshot(model)
    idx = np.array([3, 4, 9, 15, 16])
    full_f, full_j = p.rhs_jac(y, c, np.arange(model.N))
    ph_row = tuple(snap.species).index('pH')
    for seed in (np.linspace(-40, 40, model.N), np.nan):
        y[ph_row] = seed
        f, j = p.rhs_jac(y[:, idx], c, idx)
        assert f.tobytes() == full_f[:, idx].tobytes()
        assert j.tobytes() == full_j[idx].tobytes()


def _assert_receipt(report):
    assert 'pH' not in report.inventory_end
    assert 'pH' not in report.acid_base_amounts
    for name, begin in report.inventory_start.items():
        end = report.inventory_end[name]
        flux = [side.get(name, 0) for side in (
            report.top_flux, report.bottom_flux, report.nonlocal_)]
        sources = [side.get(name, 0) for side in (
            report.reaction_amounts, report.clamp_amounts,
            report.henry_amounts, report.acid_base_amounts)]
        tol = np.maximum(1e-12 * sum(abs(x) for x in (*flux, *sources)),
                         32 * np.spacing(np.maximum(abs(begin), abs(end))))
        assert np.all(abs(end - begin + sum(flux) - sum(sources)) <= tol), name
        assert_array_equal(report.acid_base_amounts[name], 0.)


@pytest.mark.parametrize('kind,N,splitting,policy', [
    ('batch', 1, 'lie', 'clip'), ('batch', 4, 'lie', 'raise'),
    ('uniform', 5, 'lie', 'raise'), ('grid', 5, 'strang', 'raise'),
])
def test_t6_ledger_signed_bg_henry_and_phase(kind, N, splitting, policy):
    extra = {} if kind == 'batch' else {'splitting': splitting}
    model = _mls(kind, N=N, **extra, negative_policy=policy)
    model.dcdt['DIC'] = '-r_carbonate + r_pH'
    if kind != 'batch':
        model.add_nonlocal_exchange('DIC', .01, c0=3.)
    _species(model, 'Gas', .25)
    model.add_partition_equilibrium('DIC', 'Gas', 2.,
                                    gas_water_ratio=.5 if kind == 'batch' else None)
    bg = model.profiles['Bg'].copy()
    report = model.step(_DT)
    _assert_receipt(report)
    if kind != 'batch':
        assert report.nonlocal_['DIC'] != 0.
    assert_array_equal(model.profiles['Bg'], bg)
    assert_array_equal(report.reaction_amounts['Bg'], 0.)
    assert report.clamp_count == 0
    expected = model.acid_base_system._solve_ph(None, concs=model._acid_base_totals(None))[0]
    snap, _, y, _ = _snapshot(model)
    assert_allclose(_root(snap, y)[0], expected, atol=1e-12, rtol=0)


def test_t6_history_column_water_flow_closes_mass_balance():
    from tests.test_column_water_flow import _flow

    model = _mls('uniform', streaming=False, negative_policy='raise')
    q = np.linspace(.002, -.001, model.N + 1)[:, None]
    flow = _flow(model, q, initial_storage=.8, theta_ratio=1.0)
    model.set_water_flow(flow, species='DIC')
    model.integrate_one_timestep(1)
    model.integrate_one_timestep(2)
    for balance in model.mass_balance().species.values():
        assert abs(balance.residual) <= 1e-12
        assert balance.acid_base == 0.
    snap, _, y, _ = _snapshot(model)
    assert_allclose(_root(snap, y)[0], model.profiles['pH'], atol=1e-13, rtol=0)


class _CompileEvents:
    def __init__(self, numba):
        from numba.core import event

        class Listener(event.Listener):
            def on_start(listener, ev):
                self.count += 1

            def on_end(listener, ev):
                pass

        self.count = 0
        self.manager = event.install_listener('numba:compile', Listener())


def _assert_daily_ph_bindings(model, bindings, arrays, pka, pkw):
    assert model._implicit_ph_bindings is bindings
    for key, row in bindings.items():
        assert arrays[key] is row
    assert_array_equal(bindings['_pml_ph_pKw'], pkw)
    for a, pka_n in enumerate(pka.values()):
        beta = -np.log(10.) * np.cumsum(pka_n, axis=1)
        for k, expected in enumerate(beta.T, 1):
            assert_allclose(bindings[f'_pml_ph_logbeta_{a}_{k}'], expected, rtol=2e-16)


@pytest.mark.parametrize('kind', ['batch', 'uniform', 'grid'])
def test_t7_mls_daily_refresh_reuses_dispatcher_and_updates_only_selected_lane(kind, monkeypatch):
    numba = pytest.importorskip('numba')
    model = _mls(kind, reaction_backend='compiled', negative_policy='raise')
    original = reaction_backend._dispatcher
    dispatchers = []

    def spy(*args, **kwargs):
        run = original(*args, **kwargs)
        dispatchers.append(run)
        return run

    monkeypatch.setattr(reaction_backend, '_dispatcher', spy)
    reaction_backend.prepare(model)
    bindings = model._implicit_ph_bindings
    arrays = bindings.copy()
    state = model.state
    _, program, y, c = _snapshot(model)
    _native(program, y, c)
    nodes = np.arange(model.N)
    events = _CompileEvents(numba)
    with events.manager:
        for day in (1, 2, 3):
            values, pka, pkw = _daily(model.N, .01 * day)
            model.set_constants(values, pKa=pka, pKw=pkw)
            if kind == 'batch':
                model.set_state(state)
            else:
                model.update_diffusion('DIC', .005 + day * .0001)
            report = model.step(_DT)
            stats = report.reaction_solver_stats
            assert stats.last_backend == 'compiled'
            assert stats.last_backend_fallback is None and stats.fallback_calls == 0
            _assert_daily_ph_bindings(model, bindings, arrays, pka, pkw)
        _, program, y, c = _snapshot(model)
        before, _ = _native(program, y, c)
        dic, water = pka['DIC'].copy(), pkw.copy()
        dic[1] += .2
        water[1] += .2
        # pKa and pKw support per-node updates. The unit scale is global.
        for update, changed in (({'pKa': {'DIC': dic}}, nodes == 1),
                                ({'pKw': water}, nodes == 1),
                                ({'conc_to_molar': .0011}, np.ones(model.N, dtype=bool))):
            model.set_constants(**update)
            c = model._reaction_constants()
            after, _ = _native(program, y, c)
            assert_array_equal(before[:, ~changed], after[:, ~changed])
            assert np.all(np.any(before[:, changed] != after[:, changed], axis=0))
            assert_allclose(after, program.rhs(y, c, nodes), atol=1e-13, rtol=1e-12)
            before = after
        assert_array_equal(bindings['_pml_ph_m'], .0011)
        reference = deepcopy(model)
        reference.reaction_backend = 'numpy'
        reference.step(_DT)
        assert model.step(_DT).reaction_solver_stats.last_backend == 'compiled'
        for name in model.profiles:
            assert_allclose(model.profiles[name], reference.profiles[name], rtol=1e-10, atol=1e-13)
    assert events.count == 0
    assert len(dispatchers) >= 5 and all(run is dispatchers[0] for run in dispatchers)


def _single_acid(*, expression='pH', backend='numpy', **kwargs):
    model = _model(reaction_backend=backend, **kwargs)
    _species(model, 'A', 1.)
    _species(model, 'Bg', np.linspace(.05, .2, model.N))
    model.add_acid(('HA', 'An'), 7., total='A')
    model.add_background_charge('Bg')
    model.dcdt['A'] = expression
    return model


def test_t8_missing_compiled_engine_uses_implicit_numpy(monkeypatch):
    def unavailable(*args):
        raise reaction_backend._Unavailable('backend_not_installed')

    monkeypatch.setattr(reaction_backend, 'integrate', unavailable)
    expected = _single_acid(expression='-pH')
    actual = _single_acid(expression='-pH', backend='compiled')
    expected.step(_DT)
    with pytest.warns(desolver.ReactionBackendWarning, match='Using NumPy ROS3'):
        stats = actual.step(_DT).reaction_solver_stats
    assert_array_equal(actual.state['A'], expected.state['A'])
    assert (stats.last_backend, stats.backend_calls, stats.fallback_calls) == ('numpy', 0, 0)
    assert stats.last_backend_fallback == 'backend_not_installed'


@pytest.mark.parametrize('method', ['BDF', 'LSODA'])
def test_t8_scipy_fallback_uses_implicit_rhs_and_live_constants(method, monkeypatch):
    model = _single_acid(expression='12 - pH', scipy_method=method, rtol=1e-9, atol=1e-12)
    model.add_water_diagnostics()
    # Force only the classification. Both SciPy and the independent reference
    # run over the real reaction interval and see changing totals.
    _, _, y, _ = _snapshot(model)
    bg = y[1]
    reference_system = phcalc.System(phcalc.Acid(pKa=[7.], charge=0),
                                      phcalc.Neutral(charge=1))

    def rhs_reference(t, totals):
        ph = reference_system._solve_ph(None, concs=[totals, bg])[0]
        return 12 - ph

    reference = desolver.ode_integrate_vectorized(
        rhs_reference, y[0], _DT, method='DOP853', rtol=1e-12, atol=1e-14)
    frozen = y[0] + _DT * rhs_reference(0., y[0])
    assert np.max(abs(frozen-reference)) > 1e-5

    def singular(*args, **kwargs):
        raise rosenbrock.SingularTangent(0, 0, 0)

    monkeypatch.setattr(rosenbrock, 'integrate', singular)
    with pytest.warns(desolver.ReactionFallbackWarning, match='singular_analytical_jacobian'):
        stats = model.step(_DT).reaction_solver_stats
    assert stats.fallback_calls == 1 and stats.last_route == f'scipy/{method}'
    assert stats.rhs_calls > 1 and stats.rhs_node_evals == stats.rhs_calls * model.N
    assert_allclose(model.state['A'], reference, rtol=1e-8)

    pka = np.full((model.N, 1), 7.)
    pka[1, 0] += .5
    model.set_acid_base_constants(pKa={'A': pka})
    reference_system = phcalc.System(phcalc.Acid(pKa=pka, charge=0),
                                      phcalc.Neutral(charge=1))
    after = desolver.ode_integrate_vectorized(
        rhs_reference, reference, _DT, method='DOP853', rtol=1e-12, atol=1e-14)
    assert model.step(_DT).reaction_solver_stats.fallback_calls == 1
    assert_allclose(model.state['A'], after, rtol=1e-8)


@pytest.mark.parametrize('backend', ['numpy', 'compiled'])
@pytest.mark.parametrize('expression', ['0.0', 'where(pH > -100, 0.0, 0.0)'])
def test_t8_invalid_root_poisons_even_unused_or_masked_lanes(backend, expression):
    model = _model(N=2)
    _species(model, 'A', .1)
    _species(model, 'Ion', .1)
    model.add_ion('Ion', 2, read_only=True)
    model.dcdt.update(A=expression, Ion='1.7e308')
    snap, p, y, c = _snapshot(model)
    y[1, 1] = 1.7e308
    nodes = np.arange(2)
    if backend == 'compiled':
        f, j = _native(p, y, c)
    else:
        f, j = p.rhs_jac(y, c, nodes)
    assert np.isfinite(f[:, 0]).all() and np.isfinite(j[0]).all()
    assert np.isnan(f[:, 1]).all() and np.isnan(j[1]).all()
    assert np.isnan(p.rhs(y, c, nodes)[:, 1]).all()
    if backend == 'compiled':
        snap.reaction_backend = 'compiled'
    key = snap._batched_program_key()
    with pytest.raises(desolver.ODESolverError, match='nonfinite_base_rhs at node 1'):
        snap._solve_batched_reactions(y, key, p, None)

    trial = _model(N=2)
    _species(trial, 'A', .1)
    _species(trial, 'Ion', [.0, .1])
    trial.add_ion('Ion', 1e306, read_only=True)
    trial.dcdt.update(A=expression, Ion='10000.0')
    trial.rates['masked'] = 'where(pH > -100, 1.0, 1.0)'
    snap, p, y, c = _snapshot(trial)
    snap.reaction_backend = backend
    snap.dt = 1.
    snap.ode_max_substeps = 1
    with pytest.raises(desolver.ODESolverError, match='attempt_limit'):
        snap._solve_batched_reactions(y, snap._batched_program_key(), p, None)
    y[1, 1] = 1.7e308
    assert np.isnan(p.rates(y, c, nodes)[0][1])


@pytest.mark.parametrize('entry', ['check', 'prepare', 'step'])
def test_t8_unsupported_implicit_ir_fails_at_setup(entry):
    model = _single_acid(expression='np.maximum(A, 1.0)')
    with pytest.raises(ValueError, match=r"dcdt\['A'\].*maximum"):
        if entry == 'prepare':
            reaction_backend.prepare(model)
        elif entry == 'check':
            model.check()
        else:
            model.step(_DT)


@pytest.mark.parametrize('backend', ['numpy', 'compiled'])
def test_t9_checkpoint_pickle_and_history_replay(backend):
    if backend == 'compiled':
        pytest.importorskip('numba')
    stream = _mls('grid', reaction_backend=backend)
    history = _mls('grid', reaction_backend=backend, streaming=False)
    for i in range(1, 5):
        uninterrupted = stream.step(_DT)
        history.integrate_one_timestep(i)
        for name in stream.profiles:
            assert stream.profiles[name].tobytes() == history.species[name].concentration[:, i].tobytes()
        if i == 2:
            restored = _mls('grid', reaction_backend=backend)
            restored.set_state(pickle.loads(pickle.dumps(stream.get_state())))
            copied = deepcopy(stream)
            unpickled = pickle.loads(pickle.dumps(stream))
        if i > 2:
            for model in (restored, copied, unpickled):
                report = model.step(_DT)
                for name in stream.profiles:
                    assert model.profiles[name].tobytes() == stream.profiles[name].tobytes()
                assert report.reaction_solver_stats == uninterrupted.reaction_solver_stats
    split = _mls('grid', mode='operator_split', reaction_backend=backend)
    split.step(_DT)
    restored = _mls('grid', reaction_backend=backend)
    restored.set_state(split.get_state())
    assert restored.current_time == _DT and restored.step_index == 1
    assert_array_equal(restored.profiles['pH'], split.profiles['pH'])
    assert restored.step(_DT).t1 == 2 * _DT


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _default_fingerprints():
    model = _mls('grid', mode='operator_split')
    _, program, _, _ = _snapshot(model)
    lowering = reaction_lowering.lower(program, tuple(model.species))
    template = reaction_backend._selected_source(lowering)
    power = reaction_backend._power_digest()
    tableau = {name: getattr(rosenbrock, name) for name in reaction_backend._TABLEAU}
    return (_digest(program.source.encode()), lowering.key, _digest(_ros3_numba.SOURCE.encode()),
            reaction_backend._template_digest(template), power,
            reaction_backend._cache_key(lowering, template, tableau, power))


def test_t10_default_kernel_and_dispatcher_golden():
    assert reaction_lowering._SCHEMA == '2'
    assert _default_fingerprints() == _DEFAULT_FINGERPRINTS


@pytest.mark.parametrize('kind', ['batch', 'uniform', 'grid'])
def test_t12_stored_equilibrium_and_reconstructed_rates(kind):
    model = _mls(kind, diagnostic=True, streaming=False)
    for i in range(1, model.time.size):
        model.integrate_one_timestep(i)
    model.reconstruct_rates()
    snap, p, _, c = _snapshot(model)
    cols = np.arange(model.N)
    for t in range(model.time.size):
        y = np.array([s.concentration[:, t] for s in model.species.values()])
        x = _root(snap, y)[0]
        assert_allclose(x, y[tuple(model.species).index('pH')], atol=1e-13, rtol=0)
        rates = p.rates(y, c, cols)
        for name, rate in zip(model.rates, rates):
            assert_allclose(rate, model.estimated_rates[name][:, t], atol=1e-13, rtol=1e-13)


@pytest.mark.parametrize('streaming', [False, True])
def test_t12_negative_ph_is_unclipped_in_history_rates_and_streaming(streaming):
    model = _model(N=1, streaming=streaming, negative_policy='clip')
    _species(model, 'Tracer', 1.)
    _species(model, 'Anion', 2.)
    model.add_ion('Anion', -1, read_only=True)
    model.rates['squared'] = '(pH - 1)**2'
    model.dcdt['Tracer'] = 'squared'
    if streaming:
        report = model.step(_DT)
        assert report.clamp_count == 0
        assert_allclose(model.profiles['pH'], -np.log10(2.), atol=1e-13, rtol=0)
        return
    for i in range(1, model.time.size):
        model.integrate_one_timestep(i)
    ph = model.species['pH'].concentration
    assert_allclose(ph, -np.log10(2.), atol=1e-13, rtol=0)
    model.reconstruct_rates()
    assert_allclose(model.estimated_rates['squared'], (ph - 1.)**2, atol=1e-13, rtol=0)
    model.constants['pH'] = 99.
    with pytest.raises(ValueError, match='pH.*reserved for acid-base diagnostics'):
        model.reconstruct_rates()


def _branch_fixed_rhs(model, y, equilibrium):
    # Independent closed forms for the charge balance and all rate terms.
    # Hold the real equilibrium fixed and use its real slope for a single
    # complex Newton correction. The neglected terms are quadratic.
    state = dict(zip(model.species, y))
    pka = _pkas(y.shape[1])
    pkw = model._acid_base_pKw
    ln10 = np.log(10.)
    system = model.acid_base_system
    real = [state[n].real for n in (*_ACIDS, *_IONS)]
    _, slope = system._charge_balance(equilibrium, real)
    charge = sum(z * state[name] for name, z in _IONS.items())
    h = 10.**(-equilibrium)
    for name, (_, _, z) in _ACIDS.items():
        ka = 10.**(-pka[name].T)
        count = len(ka)
        fractions = np.concatenate((h[None, :]**count, np.cumprod(ka, axis=0)
                                    * h**np.arange(count - 1, -1, -1)[:, None]))
        mean = ((z - np.arange(count + 1)) @ fractions) / fractions.sum(axis=0)
        charge = charge + state[name] * mean
    p = equilibrium - (1j * .001 * charge.imag) / slope
    h = np.exp(-ln10 * p)
    oh = np.exp(ln10*(p-pkw)) / .001
    ka, kb = 10.**(-pka['DIC'].T)
    co3 = .001*state['DIC']*ka*kb/(h*h+ka*h+ka*kb)
    ka = 10.**(-pka['TH2S'][:, 0])
    h2s = .001*state['TH2S']*h/(h+ka)
    ka, kb, kc = 10.**(-pka['PO4'].T)
    hpo4 = .001*state['PO4']*ka*kb*h/(h**3+ka*h*h+ka*kb*h+ka*kb*kc)
    fes = 1e-4*.001*state['Fe2']*h2s/(h*h*2)
    carbonate = .001*state['Ca2']*co3/2
    phosphate = (.001*state['Ca2'])**3*hpo4*hpo4/(h*h*2)
    rates = dict(DIC=-carbonate, TH2S=-fes, Fe2=-fes, Ca2=-carbonate-3*phosphate,
                 PO4=-phosphate, Mineral=carbonate+phosphate+fes+.001*p*oh)
    return np.array([rates.get(name, np.zeros(y.shape[1])) for name in model.species])


def _complex_step(model, y):
    p = model.acid_base_system._solve_ph(None, concs=model._acid_base_totals(None))[0]
    expected = np.empty((y.shape[1], len(y), len(y)))
    for j in range(len(y)):
        complex_y = y.astype(complex)
        complex_y[j] += 1e-25j
        expected[:, :, j] = _branch_fixed_rhs(model, complex_y, p).imag.T / 1e-25
    return expected


@pytest.mark.parametrize('kind', ['batch', 'uniform', 'grid'])
@pytest.mark.parametrize('backend', ['numpy', 'compiled'])
def test_t13_mls_standalone_jacobian_inline_diagnostic_and_sparsity(kind, backend):
    if backend == 'compiled':
        pytest.importorskip('numba')
    models = [_mls(kind, diagnostic=d) for d in (False, True)]
    results = []
    for model in models:
        snap, p, y, c = _snapshot(model)
        nodes = np.arange(model.N)
        f, j = _native(p, y, c) if backend == 'compiled' else p.rhs_jac(y, c, nodes)
        expected = _complex_step(snap, y)
        relative = np.max(abs(j-expected), axis=(1, 2)) / np.max(abs(expected), axis=(1, 2))
        assert np.max(relative) <= 1e-12
        results.append(f)

        base = _mls(kind, diagnostic=model is models[1], mode='operator_split')
        _, base_program, _, _ = _snapshot(base)
        names = tuple(snap.species)
        feedback_rows = ('DIC', 'TH2S', 'PO4', 'Ca2', 'Fe2', 'Mineral')
        fill = {(names.index(row), names.index(col))
                for row in feedback_rows for col in (*_ACIDS, *_IONS)}
        ph_idx = names.index('pH')
        base_entries = {pair for pair in base_program.ir.jac if ph_idx not in pair}
        assert set(p.ir.jac) == base_entries | fill
        diagonal = {(i, i) for i in range(len(names))}
        assert set(reaction_lowering.lower(p).stage_plan.original) == base_entries | fill | diagonal
    assert_allclose(results[0], results[1], rtol=1e-14, atol=0)


@pytest.mark.parametrize('backend', ['numpy', 'compiled'])
@pytest.mark.parametrize('total', [-1e-8, -1e-12, 0., 1e-20])
def test_t14_nonpositive_acid_totals_and_tolerated_negative_commit(total, backend):
    model = _mls(reaction_backend=backend, negative_policy='raise', negative_tol=1e-8)
    snap, p, y, c = _snapshot(model)
    nodes = np.arange(model.N)
    for name in _ACIDS:
        row = tuple(snap.species).index(name)
        adjusted = y.copy()
        adjusted[row] = total
        f, j = p.rhs_jac(adjusted, c, nodes)
        if backend == 'compiled':
            native_f, native_j = _native(p, adjusted, c)
            assert_allclose(native_f, f, rtol=1e-12, atol=1e-13)
            assert_allclose(native_j, j, rtol=1e-12, atol=1e-13)
            f, j = native_f, native_j
        assert np.isfinite(f).all() and np.isfinite(j).all()
        if total < 0:
            assert_array_equal(j[:, :, row], 0.)
        rows = [adjusted[tuple(snap.species).index(n)] for n in (*_ACIDS, *_IONS)]
        rows[:4] = [np.maximum(row, 0.) for row in rows[:4]]
        ref = snap.acid_base_system._solve_ph(None, concs=rows)[0]
        assert_allclose(_root(snap, adjusted)[0], ref, atol=1e-13, rtol=0)
    model.dcdt.update({name: '0' for name in (*_ACIDS, *_IONS)})
    if total < 0:
        state = model.state
        state['DIC'][:] = total
        model.set_state(state)
        with pytest.warns(RuntimeWarning, match='Negative total concentration'):
            report = model.step(_DT)
        assert report.reaction_solver_stats.last_backend == backend
        assert report.clamp_count == 0
        assert_array_equal(model.state['DIC'], total)
        snap, _, y, _ = _snapshot(model)
        assert_allclose(_root(snap, y)[0], model.profiles['pH'], atol=1e-13, rtol=0)


def _default_trajectory():
    model = _model('grid', mode='operator_split')
    # Freeze a pH-sensitive carbonate trajectory from the operator-split baseline.
    _species(model, 'DIC', 2.)
    _species(model, 'Bg', .25)
    _species(model, 'FeCO3', 1., solid=True)
    model.add_acid(('CO2', 'HCO3', 'CO3'), (7., 10.), total='DIC')
    model.add_background_charge('Bg')
    model.add_water_diagnostics()
    model.rates['mineral'] = 'pH / 64'
    model.dcdt.update(DIC='-mineral', FeCO3='mineral')
    path = []
    for _ in range(4):
        model.step(_DT)
        path.extend(model.profiles[name].tobytes() for name in ('DIC', 'FeCO3'))
    return _digest(b''.join(path))


def test_t10_default_trajectory_golden():
    assert _default_trajectory() == _DEFAULT_TRAJECTORY


def test_t11_implicit_native_sparse_and_dense_match_numpy(monkeypatch):
    pytest.importorskip('numba')
    model = _mls('grid', negative_policy='raise')
    for j in range(8):
        _species(model, f'Tracer{j}', .25)
    model.dcdt['Tracer0'] = '-.1*Tracer0'
    snap, p, _, _ = _snapshot(model)
    lowering = reaction_lowering.lower(p)
    assert lowering.stage_plan is not None
    reference = deepcopy(model)
    reference.step(_DT)
    names = tuple(snap.species)
    expected = np.array([reference.profiles[name] for name in names])
    ph_row = names.index('pH')
    model.reaction_backend = 'compiled'
    dispatches = []
    original = reaction_backend._dispatcher

    def record(*args):
        kernel = original(*args)
        dispatches.append('_sparse_factor' in kernel.py_func.__globals__)
        return kernel

    monkeypatch.setattr(reaction_backend, '_dispatcher', record)
    for mode in ('sparse', 'dense'):
        monkeypatch.setattr(reaction_backend, '_STAGE_LU', mode)
        dispatches.clear()
        compiled = deepcopy(model)
        report = compiled.step(_DT)
        assert report.reaction_solver_stats.last_backend == 'compiled'
        assert dispatches and all(sparse == (mode == 'sparse') for sparse in dispatches)
        endpoint = np.array([compiled.profiles[name] for name in names])
        assert_allclose(endpoint[ph_row], expected[ph_row], atol=1e-9, rtol=0)
        assert np.max(abs(endpoint-expected) / np.maximum(abs(expected), 1e-6)) <= 1e-6


_DEFAULT_FINGERPRINTS = (
    'f7f6b3b04b6a5814621f0559339c2a481cac03b7f631de6b5da2246a15cdbc00',
    'bc2b51f95e042fe7632f40052561919d1d6a61d0b9ab4092ed4aca2a8bec19bf',
    '3e206f8c139617acda37d6c539dee70ccb55d35300492aa35304a51f5cf75557',
    '740e9a70a49c5b0264cfc9061cfa21e8b47f919be5d7a1bbe6606fa587f178d8',
    '8f28ae41b4ee175be34245b18bcf66ac91d35c880ffb988a6f3733b72100a513',
    'af493900f5bef86861b83ecf9ea0168e4e23797e1ad58024d812b2d597507662',
)
_DEFAULT_TRAJECTORY = '0c29a647566226f4b129f07c50d1065363b884ee8b72bbcfe888cc57f59fc627'
