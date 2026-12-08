"""Regression coverage for the refactored execution boundaries."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from layered_dielectrics import config, phantoms


def test_sensitivity_preserves_baseline(monkeypatch, tmp_path):
    from layered_dielectrics.sensitivity import run
    monkeypatch.setattr(config, 'OUTPUT_TABLES_DIR', tmp_path / 'tables')
    # The legacy angular grid includes the singular grazing angle; its NaNs
    # are handled by the established nanmean/nanmax aggregation.
    with np.errstate(divide='ignore', invalid='ignore'):
        actual = run(phantoms.PHA10_18G(), metric='legacy')
    expected = pd.read_json(Path(__file__).parent / 'fixtures/sensitivity_PHA10_18G.json')
    assert actual['Contributor'].tolist() == expected['Contributor'].tolist()
    np.testing.assert_allclose(actual[['TE', 'TM', 'Unc. |dB']],
                               expected[['TE', 'TM', 'Unc. |dB']], atol=1e-10, rtol=1e-8)
    assert (tmp_path / 'tables/PHA10-18G.xlsx').is_file()


def test_sensitivity_defaults_to_mean_nominal_reference_rpd(monkeypatch, tmp_path):
    from layered_dielectrics.sensitivity import run
    monkeypatch.setattr(config, 'OUTPUT_TABLES_DIR', tmp_path / 'tables')
    with np.errstate(divide='ignore', invalid='ignore'):
        actual = run(phantoms.PHA10_18G())
    expected = pd.read_json(
        Path(__file__).parent / 'fixtures/sensitivity_mean_rpd_PHA10_18G.json')
    assert actual.columns.tolist() == ['Contributor', 'TE', 'TM', 'Unc. |dB']
    assert actual['Contributor'].tolist() == expected['Contributor'].tolist()
    np.testing.assert_allclose(actual[['TE', 'TM', 'Unc. |dB']],
                               expected[['TE', 'TM', 'Unc. |dB']], atol=1e-10, rtol=1e-7)
    np.testing.assert_array_equal(actual['Unc. |dB'],
                                  np.round(actual[['TE', 'TM']].max(axis=1), 3))
    saved = pd.read_excel(tmp_path / 'tables/PHA10-18G.xlsx', index_col=0)
    pd.testing.assert_frame_equal(saved, actual)


def test_mean_rpd_averages_magnitudes_with_nominal_reference():
    from layered_dielectrics.sensitivity import _uncertainty_contribution
    nominal = np.array([0.2, 0.4])
    signed_errors = np.array([-1., 1.])
    perturbed = 1 - (1-nominal)*10**(-signed_errors/10)
    # Opposite signed errors cancel if abs is incorrectly taken after mean.
    assert _uncertainty_contribution(nominal, perturbed, 'mean_rpd') == pytest.approx(1.)
    assert _uncertainty_contribution(nominal, nominal, 'mean_rpd') == 0.


def test_mean_rpd_excludes_undefined_samples():
    from layered_dielectrics.sensitivity import _uncertainty_contribution
    nominal = np.array([0.2, 1., 0.5, 0.5, np.nan])
    perturbed = np.array([0.28, 0.5, 1., 1.5, 0.2])
    with np.errstate(all='raise'):
        actual = _uncertainty_contribution(nominal, perturbed, 'mean_rpd')
    assert actual == pytest.approx(-10*np.log10(0.9))
    with pytest.raises(ValueError, match='No finite nominal-reference'):
        _uncertainty_contribution(np.array([1.]), np.array([1.]), 'mean_rpd')


def test_unknown_sensitivity_metric_is_rejected(tmp_path, monkeypatch):
    from layered_dielectrics.sensitivity import run
    monkeypatch.setattr(config, 'OUTPUT_TABLES_DIR', tmp_path / 'tables')
    with pytest.raises(ValueError, match='Unknown uncertainty metric'):
        run(metric='unknown')
    assert not (tmp_path / 'tables').exists()


@pytest.mark.parametrize('module', ['run_sensitivity', 'sensitivity'])
@pytest.mark.parametrize('metric', [None, 'mean_rpd', 'legacy'])
def test_sensitivity_cli_passes_metric(module, metric, monkeypatch):
    from importlib import import_module
    from layered_dielectrics import sensitivity
    calls = []
    monkeypatch.setattr(sensitivity, 'run', lambda pha, **kwargs:
                        calls.append((type(pha).__name__, kwargs['metric'])))
    args = ['PHA10_18G'] + ([] if metric is None else ['--metric', metric])
    import_module('layered_dielectrics.' + module).main(args)
    assert calls == [('PHA10_18G', metric or 'mean_rpd')]


def test_summary_returns_results_and_saves_default_formats(monkeypatch, tmp_path):
    from layered_dielectrics.broadband_phantom_summary import run
    monkeypatch.setattr(config, 'OUTPUT_PLOTS_DIR', tmp_path)
    result = run(phantoms.PHA24_30G_V2())
    assert result['reflection_te'].shape == (25, 200)
    assert np.isfinite(result['reflection_te']).all()
    np.testing.assert_allclose(np.abs(result['reflection_te'][:, 0]),
                               np.abs(result['reflection_tm'][:, 0]))
    assert list(tmp_path.glob('*.svg')) and list(tmp_path.glob('*.pdf'))
