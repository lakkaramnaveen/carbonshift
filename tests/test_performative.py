import numpy as np
import pytest

from carbonshift import performative as P


def _synthetic(seed=0, days=60):
    rng = np.random.default_rng(seed)
    n = days * 24
    bins = np.tile(np.arange(24), days)
    load = 100 + 10 * np.sin(np.arange(n) * 2 * np.pi / 24) + rng.normal(0, 3, n)
    ren = np.clip(rng.normal(0, 5, n), -20, 20)  # omitted renewable output
    emis = 400 * (load - ren) + rng.normal(0, 50, n)
    return bins, load, ren, emis


def _brute(x, e, bins, nb):
    dx, de, b = np.diff(x), np.diff(e), bins[1:]
    out = []
    for k in range(nb):
        s = b == k
        out.append(np.linalg.lstsq(np.column_stack([dx[s], np.ones(s.sum())]), de[s], rcond=None)[0][0])
    return np.array(out)


def test_clean_mef_matches_brute_force():
    bins, load, _, emis = _synthetic()
    assert np.allclose(P.mef_bins(load, emis, bins, 24), _brute(load, emis, bins, 24), atol=1e-9)


@pytest.mark.parametrize("seed", [1, 2])
def test_decomposition_is_exact(seed):
    bins, load, ren, emis = _synthetic(seed)
    rng = np.random.default_rng(seed + 10)
    shift = rng.normal(0, 4, len(load)) + 0.5 * ren  # state-dependent fleet
    g = 300 * shift
    dec = P.bias_decomposition(load, emis, shift, g, bins, 24)
    assert np.allclose(dec.m_reest, _brute(load + shift, emis + g, bins, 24), atol=1e-8)


def test_clock_fleet_leaves_mef_unchanged():
    """A schedule that is a function of the bin only is absorbed by the bin intercepts."""
    bins, load, _, emis = _synthetic(3)
    prof = np.where(np.arange(24) < 12, 5.0, -5.0)
    shift = prof[bins]
    g = 380 * shift
    dec = P.bias_decomposition(load, emis, shift, g, bins, 24)
    assert np.allclose(dec.m_reest, dec.m_clean, atol=1e-9)
    assert np.allclose(dec.endogeneity, 0, atol=1e-9)


def test_fleet_following_the_omitted_variable_biases_down():
    """Loading when renewables are high (emission residual low) makes the margin look cleaner."""
    bins, load, ren, emis = _synthetic(4, days=200)
    shift = 2.0 * ren  # true response = 400 g, same as the grid's
    dec = P.bias_decomposition(load, emis, shift, 400 * shift, bins, 24)
    assert (dec.endogeneity < 0).mean() > 0.9
    assert dec.m_reest.mean() < dec.m_clean.mean() - 50


def test_fleet_following_the_regressor_is_harmless():
    bins, load, _, emis = _synthetic(5, days=200)
    shift = 0.3 * (load - P.clock_of(load, bins, 24))
    dec = P.bias_decomposition(load, emis, shift, 400 * shift, bins, 24)
    assert abs(dec.m_reest.mean() - dec.m_clean.mean()) < 5


def test_experiment_runs_on_caiso():
    r = P.experiment(2022, 500.0, "mef_clock")
    assert r["claimed_pre_pct"] == pytest.approx(r["true_saving_pct"])
    assert abs(r["claimed_post_pct"] - r["true_saving_pct"]) < 0.05
