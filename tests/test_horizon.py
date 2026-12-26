import numpy as np
import pandas as pd
import pytest

from carbonshift import horizon as hz
from carbonshift import waterfill as wf


def synthetic(days=60, coal_night=True, seed=0):
    rng = np.random.default_rng(seed)
    t = pd.date_range("2022-01-01", periods=24 * days, freq="h")
    h = t.hour.to_numpy()
    solar = np.clip(np.sin((h - 6) / 12 * np.pi), 0, None) * 40 * (1 + 0.2 * rng.standard_normal(len(t))).clip(0.2)
    load = 100 + 10 * np.sin((h - 9) / 24 * 2 * np.pi) + rng.normal(0, 2, len(t))
    coal = (35 if coal_night else 0) + (8 * (h < 6) if coal_night else 0) + rng.normal(0, 1, len(t))
    coal = np.clip(coal, 0, None) if coal_night else np.zeros(len(t))
    gas = np.clip(load - solar - coal - 20, 0, None)
    d = pd.DataFrame(0.0, index=t, columns=hz.FUELS)
    d["coal"], d["gas"], d["solar"], d["nuclear"] = coal, gas, solar, 20.0
    return d


def test_reference_factors_match_ipcc_gas_and_parity_closed_form():
    f = hz.factors(*hz.REFERENCE)
    assert 470 < f["gas"] < 500  # IPCC 2014 lifecycle median 490
    assert 950 < f["coal"] < 1100
    for H in (20, 100):
        L = hz.parity_leak(H)
        assert hz.exchange_ratio(H, L) == pytest.approx(1.0, abs=1e-9)
    assert hz.parity_leak(20) < hz.parity_leak(100)
    # GWP20 at measured leakage: r between 1 and the reference
    assert 1.0 < hz.exchange_ratio(*hz.MEASURED20) < hz.exchange_ratio(*hz.REFERENCE)


def test_waterfill_draw_conserves_work_respects_cap_and_matches_closed_form():
    rng = np.random.default_rng(1)
    ci = 300 + 100 * np.sin(np.arange(24 * 30) / 24 * 2 * np.pi) + rng.normal(0, 20, 24 * 30)
    for cap in (1.1, 1.2, 1.5, np.inf):
        d = hz.waterfill_draw(ci, 0.5, cap)
        assert d.reshape(-1, 24).sum(1) == pytest.approx(np.full(30, 24.0))
        assert d.min() >= 0.5 - 1e-12
        if np.isfinite(cap):
            assert d.max() <= cap + 1e-12
        assert hz.saving(ci, d) == pytest.approx(wf.saving_waterfill(ci, 0.5, cap), rel=1e-10)
        assert hz.saving_cov(ci, d) == pytest.approx(hz.saving(ci, d), rel=1e-10)


def test_no_coal_grid_schedule_is_horizon_invariant():
    g = synthetic(coal_night=False)
    ref = hz.intensity(g, hz.factors(*hz.REFERENCE))
    for H in (20, 100):
        for L in (0.0, 0.03, 0.1):
            f = hz.factors(H, L)
            alt = hz.intensity(g, f)
            assert hz.transfer(ref, alt)["kept"] > 0.95  # lifecycle factors of clean sources break exactness slightly
            exact = {k: (0.0 if k in hz.LIFECYCLE else v) for k, v in f.items()}
            ref0 = {k: (0.0 if k in hz.LIFECYCLE else v) for k, v in hz.factors(*hz.REFERENCE).items()}
            np.testing.assert_allclose(hz.waterfill_draw(hz.intensity(g, exact)), hz.waterfill_draw(hz.intensity(g, ref0)))


def test_exchange_ratio_is_the_only_parameter_when_clean_factors_vanish():
    g = synthetic()
    base = {k: 0.0 for k in hz.FUELS}
    a = dict(base, coal=1000.0, gas=500.0, oil=800.0)
    b = dict(base, coal=2000.0, gas=1000.0, oil=1600.0)  # same r, scaled
    np.testing.assert_allclose(hz.waterfill_draw(hz.intensity(g, a)), hz.waterfill_draw(hz.intensity(g, b)))
    c = dict(base, coal=400.0, gas=500.0, oil=800.0)  # r < 1: coal nights become the clean fossil
    assert hz.transfer(hz.intensity(g, a), hz.intensity(g, c))["kept"] < 1.0


def test_marginal_signal_linear_in_factors_equals_direct_regression():
    g = synthetic(days=120)
    for f in (hz.factors(*hz.REFERENCE), hz.factors(20, 0.07)):
        lin = hz.marginal_signal(g, f)
        direct = hz.marginal_signal_direct(g, f)
        np.testing.assert_allclose(lin, direct, rtol=1e-8, atol=1e-6)


def test_coal_night_grid_flips_past_parity():
    g = synthetic(days=90)
    ref = hz.intensity(g, hz.factors(*hz.REFERENCE))
    near = hz.transfer(ref, hz.intensity(g, hz.factors(*hz.MEASURED20)))["kept"]
    far = hz.transfer(ref, hz.intensity(g, hz.factors(20, 0.15)))["kept"]
    assert near > far


def test_committed_fuelmix_has_expected_shape():
    df = hz.fuelmix(2022)
    assert set(hz.FUELS) <= set(df.columns)
    g = hz.ba_hourly(df, "MISO", 2022)
    assert g is not None and len(g) == 8760
    tot = g.to_numpy().sum()
    assert 0.25 < g.coal.sum() / tot < 0.45  # MISO 2022: about a third coal
