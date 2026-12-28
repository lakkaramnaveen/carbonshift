import numpy as np
import pandas as pd

from carbonshift import fossilmargin as fm
from carbonshift import horizon as hz


def _grid(seed=0, T=96):
    rng = np.random.default_rng(seed)
    h = np.arange(T) % 24
    load = 1 + 0.3 * np.sin(2 * np.pi * (h - 12) / 24) + 0.05 * rng.standard_normal(T)
    prof = np.clip(np.sin(np.pi * (h - 6) / 12), 0, None)
    dL = rng.standard_normal(T)
    return load, prof, dL - dL.mean()


def test_lemma_matches_resolved_target():
    for seed in range(5):
        load, prof, dL = _grid(seed)
        out = fm.structural_check(load, prof, 0.3, 0.6, dL, eps=1e-6)
        assert abs(out["exact"] - out["lemma"]) <= 1e-4 * abs(out["exact"]) + 1e-6


def test_no_curtailment_means_target_changes_nothing():
    # with no curtailment every margin is fossil (phi = 1) and sum phi dL = 0: lemma = short run
    load, prof, dL = _grid(1)
    out = fm.structural_check(load, prof, 0.15, 0.6, dL, eps=1e-6)
    assert abs(out["lemma"] - out["short_run"]) < 1e-6 * max(1.0, abs(out["short_run"]))


def test_one_fossil_fuel_gives_zero_target_signal():
    # F59 special case: if coal never sits on the margin, mu = e_bar and m^T = 0
    idx = pd.date_range("2022-01-01", periods=24 * 60, freq="h")
    rng = np.random.default_rng(3)
    load = 100 + 30 * np.sin(2 * np.pi * idx.hour / 24) + rng.normal(0, 3, len(idx))
    solar = np.clip(60 * np.sin(np.pi * (idx.hour - 6) / 12), 0, None)
    gen = pd.DataFrame(0.0, index=idx, columns=hz.FUELS)
    gen["coal"] = 20.0  # flat must-run coal: never on the margin
    gen["solar"] = solar
    gen["gas"] = np.maximum(load - solar - 20.0, 1.0)
    f = hz.factors(*hz.REFERENCE)
    b = hz.margin_shares(gen)
    eb = fm.displaced_intensity(gen, b, f)
    mT = fm.target_signal(gen, b, f, eb)
    assert np.allclose(mT, 0.0, atol=1e-6)
    assert abs(eb - f["gas"]) < 1e-6


def test_target_signal_linear_equals_direct_regression():
    idx = pd.date_range("2022-01-01", periods=24 * 120, freq="h")
    rng = np.random.default_rng(5)
    gen = pd.DataFrame(rng.uniform(5, 50, (len(idx), len(hz.FUELS))), index=idx, columns=hz.FUELS)
    f = hz.factors(*hz.REFERENCE)
    b = hz.margin_shares(gen)
    eb = fm.displaced_intensity(gen, b, f, "vre")
    assert np.allclose(fm.target_signal(gen, b, f, eb), fm.target_signal_direct(gen, f, eb), atol=1e-8)


def test_sign_of_target_signal_follows_margin_fuel():
    # coal on the margin at night, gas by day, solar by day: night m^T > 0, day m^T < 0 relative to e_bar
    idx = pd.date_range("2022-01-01", periods=24 * 90, freq="h")
    rng = np.random.default_rng(7)
    h = idx.hour.to_numpy()
    day = (h >= 8) & (h < 18)
    swing = rng.normal(0, 5, len(idx))
    gen = pd.DataFrame(0.0, index=idx, columns=hz.FUELS)
    gen["solar"] = np.where(day, 40.0, 0.0) + rng.uniform(0, 5, len(idx))
    gen["coal"] = 50 + np.where(day, 0.0, swing)
    gen["gas"] = 30 + np.where(day, swing, 0.0)
    gen["nuclear"] = 20.0
    f = hz.factors(*hz.REFERENCE)
    b = hz.margin_shares(gen)
    eb = fm.displaced_intensity(gen, b, f, "solar")
    mT = fm.target_signal(gen, b, f, eb)
    assert np.nanmean(mT[~day & (h > 0)]) > 0 > np.nanmean(mT[day & (h > 8)])


def test_margin_shares_ignore_masked_hours():
    idx = pd.date_range("2022-01-01", periods=24 * 56, freq="h")
    rng = np.random.default_rng(9)
    gen = pd.DataFrame(rng.uniform(5, 50, (len(idx), len(hz.FUELS))), index=idx, columns=hz.FUELS)
    masked = gen.copy()
    masked.iloc[24 * 7: 24 * 14] = np.nan
    b = hz.margin_shares(masked)
    assert b.notna().all().all()
