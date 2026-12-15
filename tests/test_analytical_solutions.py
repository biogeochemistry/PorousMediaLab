"""Public analytical solutions and numerical comparison examples."""

import importlib
import warnings

import numpy as np
from numpy.testing import assert_allclose
import pytest
from scipy import special

from porousmedialab import analytical_solutions as solutions


def _log_space_reference(x, t, w, D, c0):
    scale = 2 * np.sqrt(D * t)
    a = (x - w * t) / scale
    b = (x + w * t) / scale
    log_erfc = np.log(2) + special.log_ndtr(-np.sqrt(2) * b)
    return c0 / 2 * (special.erfc(a) + np.exp(w * x / D + log_erfc))


@pytest.mark.parametrize('w', [0.5, 2, -0.5])
@pytest.mark.parametrize('D', [0.5, 5])
def test_ogata_banks_matches_log_space_reference(w, D):
    x = np.linspace(0, 20, 401)
    c0 = 2.5
    assert_allclose(solutions.ogata_banks(x, 1, w, D, c0),
                    _log_space_reference(x, 1, w, D, c0), rtol=1e-12, atol=0)


def test_ogata_banks_stays_finite_when_the_direct_formula_overflows():
    x = np.linspace(0, 1, 2001)
    t, w, D, c0 = 0.1, 5, 5e-3, 1.0
    with warnings.catch_warnings(), np.errstate(all='raise'):
        warnings.simplefilter('error')
        actual = solutions.ogata_banks(x, t, w, D, c0)
        expected = _log_space_reference(x, t, w, D, c0)
        assert np.all(np.isfinite(actual))
        assert np.all((0 <= actual) & (actual <= c0))
        assert np.all(np.diff(actual) <= 0)
        assert_allclose(actual, expected, rtol=1e-12, atol=0)

    b = (x + w * t) / (2 * np.sqrt(D * t))
    with np.errstate(over='ignore', invalid='ignore'):
        old_second_term = np.exp(w * x / D) * special.erfc(b)
    assert np.isnan(old_second_term).any()


@pytest.mark.parametrize('w', [-50, 50])
def test_ogata_banks_preserves_scalar_inlet_concentration(w):
    # For reverse flow, b is below the overflow threshold of erfcx.
    result = solutions.ogata_banks(0, 1, w, 0.5, c0=3.0)
    assert isinstance(result, np.ndarray)
    assert result.shape == ()
    assert result.dtype == np.float64
    assert_allclose(result, 3.0, rtol=1e-14, atol=0)


def test_ogata_banks_preserves_array_like_shape():
    result = solutions.ogata_banks([[0, 1], [1, 0]], 1, 1, 0.5)
    assert result.shape == (2, 2)
    assert result.dtype == np.float64
    assert_allclose(result.diagonal(), 1, rtol=1e-14, atol=0)


@pytest.mark.parametrize('overrides', [
    {'t': 0}, {'D': 0}, {'x': [-1, 0]}, {'x': [0, np.nan]},
    {'t': np.inf}, {'w': np.nan}, {'D': np.inf}, {'c0': np.nan},
])
def test_ogata_banks_rejects_invalid_input(overrides):
    inputs = dict(x=[0, 1], t=1, w=0.5, D=1, c0=1)
    with pytest.raises(ValueError, match='Ogata-Banks'):
        solutions.ogata_banks(**(inputs | overrides))


@pytest.mark.slow
@pytest.mark.parametrize(('demo', 'tolerance'), [
    ('reaction_equation_plot', 2e-13),  # Baseline error: 4.87e-14.
    ('transport_equation_plot', 2e-4),  # Baseline error: 4.58e-5.
    ('transport_equation_boundary_effect', 4e-5),  # Upstream baseline error: 1.05e-5.
])
def test_demos_return_quantitative_comparisons_without_plotting(monkeypatch, demo, tolerance):
    import matplotlib.pyplot as plt

    def unexpected_plot(*args, **kwargs):
        pytest.fail('plot=False opened a figure')

    monkeypatch.setattr(plt, 'figure', unexpected_plot)
    result = getattr(solutions, demo)(plot=False)
    assert isinstance(result, solutions.Comparison)
    assert result.coordinate.shape == result.numerical.shape == result.analytical.shape
    errors = np.abs(result.numerical - result.analytical)
    if demo == 'transport_equation_boundary_effect':
        upstream = result.coordinate <= result.coordinate[-1] / 2
        assert np.max(errors[~upstream]) > tolerance
        errors = errors[upstream]
    assert result.max_abs_error == np.max(errors)
    assert result.max_abs_error <= tolerance


def test_reaction_comparison_plots_and_reports_an_undershoot(monkeypatch):
    import matplotlib.pyplot as plt

    def undershoot(*args, **kwargs):
        return {'C': 0.0}, {}, {}

    displayed = []

    def check_figure():
        axes = plt.gcf().axes
        assert len(axes) == 1
        assert len(axes[0].lines) == 1
        assert len(axes[0].collections) == 1
        displayed.append(True)

    monkeypatch.setattr(solutions.desolver, 'ode_integrate', undershoot)
    monkeypatch.setattr(plt, 'show', check_figure)
    backend = plt.get_backend()
    plt.switch_backend('Agg')
    try:
        result = solutions.reaction_equation_plot()
        assert displayed == [True]
        assert_allclose(result.max_abs_error, np.exp(-0.002), rtol=1e-15, atol=0)
    finally:
        plt.close('all')
        plt.switch_backend(backend)


def test_import_preserves_matplotlib_style():
    import matplotlib

    with matplotlib.rc_context({'axes.grid': False}):
        before = matplotlib.rcParams.copy()
        importlib.reload(solutions)
        assert matplotlib.rcParams.copy() == before


# --- Issue #167 show= and ax= contract tests (A1-A4) ---


def test_a1_reaction_equation_plot_show_false(monkeypatch):
    import matplotlib.pyplot as plt

    def _no_show():
        pytest.fail('show=False called plt.show()')

    def _fast_step(*args, **kwargs):
        return {'C': 0.5}, {}, {}

    monkeypatch.setattr(solutions.desolver, 'ode_integrate', _fast_step)
    monkeypatch.setattr(plt, 'show', _no_show)
    backend = plt.get_backend()
    plt.switch_backend('Agg')
    try:
        before = len(plt.get_fignums())
        result = solutions.reaction_equation_plot(show=False)
        assert isinstance(result, solutions.Comparison)
        assert len(plt.get_fignums()) == before + 1
    finally:
        plt.close('all')
        plt.switch_backend(backend)


def test_a2_reaction_equation_plot_with_ax_no_tight_layout(monkeypatch):
    import matplotlib.pyplot as plt

    def _fast_step(*args, **kwargs):
        return {'C': 0.5}, {}, {}

    monkeypatch.setattr(solutions.desolver, 'ode_integrate', _fast_step)
    backend = plt.get_backend()
    plt.switch_backend('Agg')
    try:
        fig, ax = plt.subplots(constrained_layout=True)
        before = len(plt.get_fignums())
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            result = solutions.reaction_equation_plot(show=False, ax=ax)
        assert isinstance(result, solutions.Comparison)
        assert len(plt.get_fignums()) == before
        assert len(ax.lines) == 1
        assert len(ax.collections) == 1
    finally:
        plt.close('all')
        plt.switch_backend(backend)


@pytest.mark.parametrize('demo', [
    'reaction_equation_plot',
    'transport_equation_plot',
    'transport_equation_boundary_effect',
])
def test_a3_plot_false_with_ax_raises(demo):
    import matplotlib.pyplot as plt

    backend = plt.get_backend()
    plt.switch_backend('Agg')
    try:
        fig, ax = plt.subplots()
        with pytest.raises(ValueError, match='^ax requires plot=True$'):
            getattr(solutions, demo)(plot=False, ax=ax)
        plt.close(fig)
    finally:
        plt.close('all')
        plt.switch_backend(backend)


def test_a4_plot_comparison_returns_axes():
    import matplotlib.pyplot as plt

    backend = plt.get_backend()
    plt.switch_backend('Agg')
    try:
        x = np.linspace(0, 1, 11)
        ax = solutions._plot_comparison(x, x, x, stride=2, show=False)
        assert ax is plt.gca()
        assert len(ax.lines) == 1
        assert len(ax.collections) == 1
    finally:
        plt.close('all')
        plt.switch_backend(backend)
